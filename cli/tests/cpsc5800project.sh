#!/bin/bash

source ./cli/utils/utils.sh
activate_uv_env

pytest tests/cpsc5800project/utils/test_path.py
pytest tests/cpsc5800project/utils/test_wandb.py