#!/bin/bash

for model in SASRec BERT4Rec GRU4Rec FPMC NextItNet NARM; do
    for task in {app,event,domain}_pred; do
        python run_recbole.py -m ${model} -d ${task} -c config/config_${task}.yaml
    done
done

