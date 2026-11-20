"""SageMaker entry: runs distilbert/train.py on the GPU, writing hf_ckpt/ + history.json to /opt/ml/model
(SageMaker uploads that folder to S3 as model.tar.gz when the job ends)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run(["nvidia-smi"])
cmd = [sys.executable, "-u", os.path.join(HERE, "distilbert", "train.py"), "--out", "/opt/ml/model"] + sys.argv[1:]
print("RUN", " ".join(cmd), flush=True)
sys.exit(subprocess.call(cmd, cwd=HERE))
