#!/usr/bin/env python3
"""CPU-only invariants for Round 36; no retained checkpoint is loaded."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from eaimath.frontier36 import CHALLENGERS, fixed_choice, layer_index, role, viterbi_binary


def main():
    mlp="model.language_model.layers.2.mlp.gate_proj.weight"
    gdn="model.language_model.layers.2.linear_attn.in_proj_qkv.weight"
    full="model.language_model.layers.3.self_attn.q_proj.weight"
    assert (role(mlp),role(gdn),role(full)) == ("mlp","gdn","full")
    assert layer_index(full)==3 and fixed_choice("x_early",gdn) and not fixed_choice("x_late",gdn)
    assert fixed_choice("x_mlp",mlp) and fixed_choice("x_gdn",gdn) and fixed_choice("x_full",full)
    assert viterbi_binary([(0,2),(0,2),(2,0)],3)==[0,0,0]
    assert viterbi_binary([(0,5),(5,0),(5,0)],1)==[0,1,1]
    assert len(CHALLENGERS)==8
    spec=importlib.util.spec_from_file_location("r36_collector",Path("scripts/148_collect_round36.py"))
    collector=importlib.util.module_from_spec(spec); spec.loader.exec_module(collector)
    assert collector.failure_kind({"correct":False,"predicted":"7","finished":True,"response":"ok","num_generated_tokens":12})=="finished_wrong"
    assert collector.failure_kind({"correct":False,"predicted":None,"finished":True,"response":"","num_generated_tokens":12})=="parse_failure"
    print("Round 36 CPU smoke: PASS")


if __name__=="__main__": main()
