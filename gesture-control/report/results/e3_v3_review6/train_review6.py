from pathlib import Path
import os, shutil, json, hashlib
from ultralytics.utils import YAML
from ultralytics import YOLO

root = Path.home() / "lab/final"
work = Path(__file__).resolve().parent
src = root / "data/selfcollected"
for kind in ("images","labels"):
    target = work / "selfcollected" / kind / "train"
    target.mkdir(parents=True, exist_ok=True)
    files = sorted((src / kind / "train").glob("*.jpg" if kind=="images" else "*.txt"))
    files.extend((work/"supplement").glob("*.jpg" if kind=="images" else "*.txt"))
    assert len({p.name for p in files})==1158, (kind,len(files))
    for p in files:
        if kind=="images":
            if not (target/p.name).exists(): os.link(p,target/p.name)
        else:
            shutil.copyfile(p,target/p.name)
review = {}
for i in (28,32,36,40,44,48):
    name = f"click_right_04_f{i:04d}.txt"
    p = work / "selfcollected/labels/train" / name
    old = p.read_text().split()
    corrected = (work/name).read_text().split()
    assert len(old)==len(corrected)==5 and old[1:]==corrected[1:] and corrected[0]=="4" and old[0] in ("4","5")
    review[name] = [old,corrected]
    shutil.copyfile(work/name,p)
(work/"label_changes.json").write_text(json.dumps(review,indent=2))
cfg = YAML.load(root/"data/mix_e3.yaml")
cfg["train"][1] = str(work/"selfcollected/images/train")
mix = work/"mix_v3.yaml"
YAML.save(mix,cfg)
base = root/"runs/e3_finetune_v2/weights/best.pt"
print("v2 sha256",hashlib.sha256(base.read_bytes()).hexdigest(),flush=True)
YOLO(base).train(data=str(mix),epochs=30,patience=10,imgsz=640,batch=16,device=0,lr0=.001,project=str(work),name="training")
best=YOLO(work/"training/weights/best.pt")
metrics={}
for key,data in [("public",mix),("self",root/"data/self_val.yaml")]:
    m=best.val(data=str(data),device=0,project=str(work),name="val_"+key)
    metrics[key]={"map50":float(m.box.map50),"map50_95":float(m.box.map)}
(work/"metrics.json").write_text(json.dumps(metrics,indent=2))
