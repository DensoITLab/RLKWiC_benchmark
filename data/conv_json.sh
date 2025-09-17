#!/bin/bash

for p in $(seq 1 8); do
    cd p${p}
    echo p${p}
    python ../conv_json.py &
    cd -
done

wait
