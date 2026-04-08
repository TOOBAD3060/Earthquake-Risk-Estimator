"""
earthquake-aftershock-risk-scorer.py  —  OpenGradient Verifiable AI Model #041
==========================================================
NAME    : Earthquake Aftershock Risk Scorer
DESC    : Scores probability of significant aftershocks following an earthquake.
USE     : Disaster response, structural engineering, seismic monitoring.

INPUT   : 'quake_feat'  shape [1, 5]  float32
#   [0] main_shock_magnitude_norm
#   [1] depth_norm
#   [2] fault_type
#   [3] days_since_main
#   [4] historical_aftershocks
OUTPUT  : 'aftershock_risk'  shape [1, 1]  float32
#   [0] aftershock_risk

ARCH    : quake_feat[1,5] -> MatMul W[5,1] -> Add B[1,1] -> Sigmoid -> aftershock_risk[1,1]
OPSET   : 13  |  IR: 7

PLAYGROUND JSON:
  {"quake_feat": [[0.0, 0.0, 0.0, 0.0, 0.0]]}

RUN     : pip install opengradient python-dotenv numpy && python earthquake-aftershock-risk-scorer.py
"""
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

PRIVATE_KEY   = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID     = os.getenv("MODEL_CID_041", os.getenv("MODEL_CID", "PASTE_CID_MODEL_041"))
FEATURE_NAMES = ['main_shock_magnitude_norm', 'depth_norm', 'fault_type', 'days_since_main', 'historical_aftershocks']
OUTPUT_NAMES  = ['aftershock_risk']
IN_NAME       = 'quake_feat'
OUT_NAME      = 'aftershock_risk'


def extract(values):
    assert len(values)==5, f"Need 5 values, got {len(values)}"
    return np.array([values], dtype=np.float32)


def run_local(values):
    W = np.array([[2.5], [-1.0], [1.5], [-1.5], [1.8]], dtype=np.float32)
    B = np.array([[0.0]], dtype=np.float32)
    s = (1/(1+np.exp(-(extract(values)@W+B)))).flatten()
    t = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),"tx_hash":"LOCAL","mode":"local"}


def run_onchain(values):
    import opengradient as og
    c = og.Client(private_key=PRIVATE_KEY)
    r = c.inference.infer(model_cid=MODEL_CID,
            model_input={IN_NAME: extract(values)},
            inference_mode=og.InferenceMode.VANILLA)
    raw = r.model_output.get(OUT_NAME) or list(r.model_output.values())[0]
    s   = np.array(raw).flatten()
    t   = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),
            "tx_hash":r.transaction_hash,
            "explorer":f"https://explorer.opengradient.ai/tx/{r.transaction_hash}",
            "mode":"onchain"}


def show(res, vals):
    print(f"\n  #041 Earthquake Aftershock Risk Scorer")
    for n,v in zip(FEATURE_NAMES,vals): print(f"    {n:<38} = {v}")
    print(f"  Prediction : {res['prediction']}")
    print(f"  Confidence : {res['confidence']:.1%}")
    print(f"  Scores     : {res['scores']}")
    if res["mode"]=="onchain":
        print(f"  TX Hash    : {res['tx_hash']}")
        print(f"  Explorer   : {res.get('explorer','')}")
    else: print("  [LOCAL MODE — add .env with PRIVATE_KEY + MODEL_CID_041]")


def main():
    use_chain = PRIVATE_KEY!="0xYOUR_PRIVATE_KEY" and MODEL_CID!="PASTE_CID_MODEL_041"
    sample = [1.0, 1.0, 1.0, 1.0, 1.0]
    res = run_onchain(sample) if use_chain else run_local(sample)
    show(res, sample)
    while True:
        try: raw = input(f"  Input (5 values): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if raw.lower() in ("q","quit"): break
        try:
            vals = [float(x.strip()) for x in raw.split(",")]
            show(run_onchain(vals) if use_chain else run_local(vals), vals)
        except Exception as e: print(f"  Error: {e}")

if __name__=="__main__": main()