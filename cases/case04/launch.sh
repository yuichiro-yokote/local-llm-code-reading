# CEVAL_SOURCE_BEGIN:case04/launch.sh
#!/usr/bin/env bash
python -c 'from configuration import resolve; print(resolve(["--config", "experiment.json", "--batch-size", "16"]))'
# CEVAL_SOURCE_END:case04/launch.sh
