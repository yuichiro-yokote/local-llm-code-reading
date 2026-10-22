# CEVAL_SOURCE_BEGIN:case03/data.py
def load_rows():
    return [(2.0, 0), (8.0, 1), (5.0, 1)]

def prepare(rows):
    return [x / 10.0 for x, _ in rows], [y for _, y in rows]
# CEVAL_SOURCE_END:case03/data.py
