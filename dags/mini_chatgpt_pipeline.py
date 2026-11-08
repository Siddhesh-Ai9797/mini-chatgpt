"""
Airflow pipeline that runs every stage in order. Triggered by hand, no schedule.
Copy this file into your Airflow dags folder.
"""
# TODO: with DAG("mini_chatgpt_pipeline", schedule=None, start_date=..., catchup=False):
#   BashOperator tasks, each runs `python -m <module>` from the project folder:
#     train_tokenizer   -> tokenizer.train_tokenizer
#     prepare_pretrain  -> data.prepare_pretrain
#     pretrain          -> train.pretrain
#     eval_pretrain     -> eval.evaluate --ckpt artifacts/checkpoints/pretrain/latest.pt
#     chat_train        -> train.chat_train
#     sft               -> train.sft
#     dpo               -> train.dpo
#     eval_final        -> eval.evaluate --ckpt artifacts/checkpoints/dpo/latest.pt --full
#     build_image       -> docker build -t mini-chatgpt:latest .
#
#   train_tokenizer >> prepare_pretrain >> pretrain >> eval_pretrain >> chat_train >> sft >> dpo >> eval_final >> build_image
#
# Tip: pretraining runs for a day or more. Give that task execution_timeout of 72 hours.
