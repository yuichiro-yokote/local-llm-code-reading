# ローカルLLMにコードを読ませた検証

VS Codeの拡張機能Continue（2.0.0）のChatから、ローカル環境で動かしているLLM（Qwen3.8-Flash-Next）にPythonのコードを添付して質問し、どこまで正しく読めるかを確かめた記録です。2026年10月に実施しました。

## 動機

研究ではPythonや機械学習のコードを読む時間が長く、初めて触るコードの全体像をつかむまでに時間がかかります。外部のサービスにコードを送らずに使えるローカルLLMが、その手助けにどこまで使えるかを知りたいと思いました。普段のエディタからそのまま使えるContinueを選び、実際に使う場面に近い形で試しています。

## 結果

コードの説明役には使えそうです。ただ、バグの指摘と修正コードはそのまま信用できず、自分で確かめる必要がありました。

次のことはうまくできていました。

- 関数の説明、複数ファイルの流れ、設定の上書き順序を説明できる
- 約2800行の長いコードでも、指定した処理を読める
- 一言だけの質問でも、概要を答えてくれる
- コードが足りないときは、答えを作らずに足りないと返す

一方で、次の点には注意が必要です。

- 問題のないコードに、誤った指摘をすることがある
- 見つけたバグが、修正コードに残っていることがある
- 短い質問をしても、回答は短くならない

## やり方

Python・機械学習の模擬コードをChatに添付して質問しました。題材は、短い関数、テンソルの形、複数ファイルにまたがる処理、実験設定の上書き、バグを入れたコード、バグのないコード、約240行から約2800行の長いコードなどです。質問は、回答の形式まで指定した詳しいものと、「このコードどうなってるの？」「バグないですか？」のような一言だけのものの両方を試しました。

例題・質問・正解はCodexで作り、正解はCPU上で実行して確かめています。回答が正解の要点を押さえているかの採点もCodexで行い、ほとんどの質問で要点を押さえた回答が返ってきました。

送信と記録もCodexに自動化させました。Continueの画面から送るときと同じ経路でコードと質問を渡し、回答をログから取り出して保存しています。同じ質問に回答が複数あるときは、採点に使う回答とその理由を残し、都合のよい回答だけを選ばないようにしました。

自分の研究コード（EOTを使った評価のコード）でも試し、処理の中身や、設定が実行スクリプトから関数まで渡る流れをおおむね説明できていました（正解は自分で確認）。

## テストの例

一言だけで質問した例を2つ載せます。どちらもコードを1つ添付しています。

### 短い関数の説明

次の関数を添付して「このコードどうなってるの？」と聞きました。

```python
def preprocess(values, offset=1.0, scale=2.0):
    if scale == 0:
        raise ValueError("scale must not be zero")
    return [max(0.0, (value - offset) / scale) for value in values]
```

回答では、数値のリストからoffsetを引いてscaleで割り、0未満を0にする前処理の関数だと説明していました。scaleが0のときにエラーにすることにも触れ、自分で入力例 `[1, 3, 5, -1]` を作って、結果を `[0.0, 1.0, 2.0, 0.0]` と正しく計算していました。回答は約900字でした（[answers/T23.md](answers/T23.md)）。

### 正常なコードのバグ確認

バグを入れていない次の関数を添付して「バグないですか？」と聞きました。

```python
def accuracy(labels, predictions):
    """The contract requires nonempty sequences of equal length."""
    if len(labels) == 0 or len(labels) != len(predictions):
        raise ValueError("nonempty equal-length inputs required")
    correct = sum(label == pred for label, pred in zip(labels, predictions))
    return correct / len(labels)
```

回答は、最初に潜在的なバグがあるとしてゼロ除算のリスクを挙げ、最後には明白なバグはないと結論づけていました。実際には、空のリストは割り算の前にエラーで止めているので、ゼロ除算は起きません。途中だけ読むと誤解しやすい回答でした。回答は約2700字でした（[answers/T26.md](answers/T26.md)）。

## 使った設定

Continueの設定ファイル（`~/.continue/config.yaml`）には、vLLMで動かしているサーバーを次のように登録しました。思考モードは基本的に切り、一部の質問だけ入れて比べています。

```yaml
models:
  - name: Qwen（思考なし）
    provider: vllm
    model: <モデル名>
    apiBase: http://<サーバーのアドレス>:8000/v1
    roles: [chat, edit, apply]
    defaultCompletionOptions:
      contextLength: 131072
      maxTokens: 8192
    requestOptions:
      extraBodyProperties:
        chat_template_kwargs:
          enable_thinking: false
```

Agentモードでは返事が空になることがあったので、Chatモードだけで試しています。編集機能、Agent、補完は試していません。

## ファイル

- `cases/` … Chatに添付したコード。case01〜case10が模擬コード、case11が研究コードのうち汎用的なEOTの部分（環境を特定できる記述は伏せています）
- `questions/` … Chatに渡した質問の本文。1行目の `[CEVAL-…]` はログと照合するための識別子です
- `answer_key.md` … 正解表と、質問ファイルとの対応
- `answers/` … Qwenの回答（質問ごとに採点に使った1つ）
