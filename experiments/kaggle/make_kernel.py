"""Create a single-run Kaggle kernel folder: python make_kernel.py <name> "<deplag_phase1.py args>"."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
name, cli = sys.argv[1], sys.argv[2]
nb = json.load(open(os.path.join(HERE, "deplag_phase1_kaggle.ipynb"), encoding="utf-8"))
head = nb["cells"][:3]  # header, pip install, %%writefile of the current deplag_phase1.py
assert head[2]["source"].startswith("%%writefile")


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


nb["cells"] = head + [code(f"!python /kaggle/working/deplag_phase1.py {cli}"),
                      code(f"!cd /kaggle/working && zip -qr {name}_results.zip deplag_phase1 -x '*/best_model/*' '*/checkpoint-*/*' && ls -lh {name}_results.zip")]
d = os.path.join(HERE, "kernels", name)
os.makedirs(d, exist_ok=True)
json.dump(nb, open(os.path.join(d, f"{name}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"bipin14/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
           "enable_internet": True, "dataset_sources": ["bipin14/deplag-splits"], "competition_sources": [],
           "kernel_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
print(d, "->", cli)
