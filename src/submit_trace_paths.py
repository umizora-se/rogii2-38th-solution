"""坑井 id -> 画像のパス (submit_trace.py の paths と同じ)"""
import pandas as pd
def paths(part):
    if part == 'test':
        from predict_test import find_tif
        return {i: find_tif(i) for i in pd.read_csv('data/sample_submission.csv', dtype=str).id}
    from data import well_list
    return {w[0]: w[2] for w in well_list([part])}
