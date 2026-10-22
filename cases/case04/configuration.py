# CEVAL_SOURCE_BEGIN:case04/configuration.py
import argparse
import json

def resolve(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    cli = parser.parse_args(argv)
    values = {"batch_size": 32, "epochs": 10, "seed": 0}
    with open(cli.config, encoding="utf-8") as stream:
        values.update(json.load(stream))
    if cli.batch_size is not None:
        values["batch_size"] = cli.batch_size
    return values
# CEVAL_SOURCE_END:case04/configuration.py
