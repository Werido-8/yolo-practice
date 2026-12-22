"""Freeze independent candidate junction cases.

Real cases: coordinates in the native embedded-image pixels of the textbook compilation
(images extracted with PyMuPDF doc.extract_image(xref)); only the six development
pages are used. The sealed plant drawing is never opened.
Synthetic cases: deterministic renders (cv2 lines only), seeds recorded per case.

Usage: python -I build_frozen.py <scratch_dir>   (scratch_dir holds p0xx.* extracts; synthetic
PNGs are written to <scratch_dir>/syn/). Outputs frozen_cases.json / frozen_cases.md here.
"""
import hashlib, json, random, sys, datetime
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from probe import load, arms, snap

HERE = Path(__file__).parent
SCRATCH = Path(sys.argv[1])
FILES = {"p023": "p023.jpeg", "p032": "p032.png", "p040": "p040.png",
         "p044": "p044.png", "p047": "p047.png", "p057": "p057.png"}
SPLIT = {"p057": "internal_val"}  # manifest split; every other page is train
FAMILY = {"p023": "thermal_plant_main", "p032": "single_bus", "p040": "breaker_and_half",
          "p044": "unit_connection", "p047": "bridge_connection", "p057": "auxiliary_supply"}
SRC_SHA = "73f7a98c361b71423d4af86629117f8a43fabbc0221ad991e3768291bfb4255d"  # compilation PDF (manifest)

# (id, page, approx x, y, join_kind, truth, short_lead, basis)
REAL = [
 ("R01","p032",288,88,"t_junction","connected",False,"WL1 vertical meets earthing-switch horizontal; no dot, T geometry"),
 ("R02","p032",93,88,"bend","connected",False,"horizontal from QE top bar turns down at its end"),
 ("R03","p032",818,413,"t_junction","connected",False,"WL3 column lands on busbar W"),
 ("R04","p032",432,413,"t_junction","connected",True,"28 px lead from busbar W down to QS1 top bar"),
 ("R05","p040",253,157,"t_junction","connected",False,"WL1 riser reaches busbar W2 beneath the disconnector"),
 ("R06","p040",252,405,"bend","connected",False,"riser turns left to the QS31/QS22 junction"),
 ("R07","p040",248,878,"unmarked_crossing","uncertain",False,"G1 lead passes busbar W1; no dot, drawing uses no dots anywhere"),
 ("R08","p040",625,878,"unmarked_crossing","uncertain",False,"G3 lead passes busbar W1; no dot, no crossing convention"),
 ("R09","p040",625,401,"bend","connected",False,"G3 lead turns into QS-column junction"),
 ("R10","p040",744,640,"bend","connected",False,"WL3 riser turns left into the QS21 junction"),
 ("R11","p044",580,308,"bend","connected",False,"transformer tertiary lead turns up to QS31"),
 ("R12","p044",48,17,"t_junction","connected",False,"busbar tap down to QS22"),
 ("R13","p044",393,17,"t_junction","connected",True,"short stub from busbar to QS22 top bar"),
 ("R14","p047",742,273,"t_junction","connected",True,"23 px lead from column to QF3 end bar"),
 ("R15","p047",1042,273,"t_junction","connected",True,"27 px lead from column to QF3 end bar"),
 ("R16","p047",105,358,"t_junction","connected",True,"40 px lead from column to QF3 end bar"),
 ("R17","p047",890,480,"dashed_linkage","not_connected",False,"dashed mechanical linkage QS1-QS2 is not a conductor"),
 ("R18","p057",95,368,"t_junction","connected",False,"vertical taps upper busbar"),
 ("R19","p057",95,398,"unmarked_crossing","uncertain",False,"same vertical passes lower busbar; no dot, no convention"),
 ("R20","p057",149,282,"t_junction","connected",False,"riser meets horizontal joining two disconnectors"),
 ("R21","p057",480,282,"t_junction","connected",True,"32 px lead from transformer column to isolator bar"),
 ("R22","p057",607,283,"bend","connected",False,"horizontal turns down to breaker"),
 ("R23","p023",53,229,"marked_crossing","connected",False,"filled dot on W5 where column crosses; dot convention used on this drawing"),
 ("R24","p023",97,256,"marked_crossing","connected",False,"filled dot on W4"),
 ("R25","p023",53,254,"unmarked_crossing","not_connected",False,"same column crosses W4 with no dot while neighbours use dots deliberately"),
 ("R26","p023",97,229,"unmarked_crossing","not_connected",False,"column crosses W5 with no dot; dot convention evident"),
 ("R27","p023",253,609,"marked_crossing","connected",False,"filled dot at 10 kV bus W3"),
]
BASIS_NOTE = {"not_connected": "dot-convention reading (drawing marks intended joins with dots); confidence medium"}

def syn_canvas(rng):
    return np.full((200, 200), 255, np.uint8), rng.choice([2, 3, 4]), rng.randint(-6, 6), rng.randint(-6, 6)

def make_syn(idx, name, kind, truth, short_lead, note, seed):
    rng = random.Random(seed)
    img, w, jx, jy = syn_canvas(rng)
    cx, cy = 100+jx, 100+jy
    line = lambda a, b, ww=None: cv2.line(img, a, b, 0, ww or w)
    devices = []
    if name == "t": line((20,cy),(180,cy)); line((cx,cy),(cx,170))
    elif name == "bend": line((20,cy),(cx,cy)); line((cx,cy),(cx,170))
    elif name == "dot4": line((20,cy),(180,cy)); line((cx,30),(cx,170)); cv2.circle(img,(cx,cy),w+3,0,-1)
    elif name == "plain_cross": line((20,cy),(180,cy)); line((cx,30),(cx,170))
    elif name == "hop":
        line((20,cy),(cx-10,cy)); line((cx+10,cy),(180,cy)); line((cx,30),(cx,170))
        cv2.ellipse(img,(cx,cy),(10,10),0,180,360,0,w)
    elif name == "gap": line((20,cy),(180,cy)); line((cx,cy+9+w),(cx,170))
    elif name == "short_lead_dev":  # 12 px lead from bus to a device box
        line((20,cy),(180,cy)); line((cx,cy),(cx,cy+12)); cv2.rectangle(img,(cx-14,cy+12),(cx+14,cy+44),0,w); devices.append([cx-14,cy+12,cx+14,cy+44])
    elif name == "adjacent_boxes":
        cv2.rectangle(img,(cx-40,cy-16),(cx-5,cy+16),0,w); cv2.rectangle(img,(cx+5,cy-16),(cx+40,cy+16),0,w)
        devices += [[cx-40,cy-16,cx-5,cy+16],[cx+5,cy-16,cx+40,cy+16]]
        line((20,cy),(cx-40,cy)); line((cx+40,cy),(180,cy))
    elif name == "near_miss_box":
        cv2.rectangle(img,(cx+24,cy-16),(cx+60,cy+16),0,w); devices.append([cx+24,cy-16,cx+60,cy+16]); line((20,cy),(cx-2,cy))
    elif name == "through_box":
        cv2.rectangle(img,(cx-20,cy-16),(cx+20,cy+16),0,w); devices.append([cx-20,cy-16,cx+20,cy+16])
        line((20,cy),(cx+20,cy)); line((cx-20,cy),(180,cy))   # one continuous stroke drawn through the symbol
    elif name == "thick_bus": line((20,cy),(180,cy),7); line((cx,cy),(cx,170))
    elif name == "dot_t": line((20,cy),(180,cy)); line((cx,cy),(cx,170)); cv2.circle(img,(cx,cy),w+3,0,-1)
    elif name == "parallel": line((20,cy),(180,cy)); line((20,cy+6+w),(180,cy+6+w))
    path = SCRATCH/"syn"; path.mkdir(exist_ok=True)
    f = path/f"S{idx:02}.png"; cv2.imwrite(str(f), img)
    ink = img < 128
    a = arms(ink, cx, cy, 60)
    return {"id": f"S{idx:02}", "origin": "synthetic", "annotation_type": "合成",
            "source": {"generator": "training/independent/build_frozen.py", "template": name,
                       "seed": seed, "canvas_px": [200,200], "image_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                       "image_file": f"syn/S{idx:02}.png (regenerated, not committed)"},
            "split_group": f"synthetic_template:{name}", "center_px": [cx, cy],
            "local_geometry": {"arm_lengths_px": a, "stroke_width_px": w, "devices_bbox_px": devices},
            "join_kind": kind, "truth_relation": truth, "short_lead": short_lead, "truth_basis": note,
            "claim_scope": "synthetic: determinism/guard checks only; not evidence of business generalisation"}

SYN = [("t","t_junction","connected",False,"T by construction"),
 ("bend","bend","connected",False,"L corner by construction"),
 ("dot4","marked_crossing","connected",False,"filled dot on four-way crossing"),
 ("plain_cross","unmarked_crossing","uncertain",False,"plain crossing, no convention declared"),
 ("hop","explicit_crossover","not_connected",False,"hop arc = explicit cross-over, by construction"),
 ("gap","gap_break","not_connected",False,"stub stops short of the bus with a visible gap"),
 ("short_lead_dev","t_junction","connected",True,"12 px lead bus->device box"),
 ("adjacent_boxes","cross_device_guard","not_connected",False,"two device boxes 10 px apart; wires only on outer sides; no edge across the pair"),
 ("near_miss_box","port_near_no_connection","not_connected",False,"line ends 26 px short of device face; no port edge"),
 ("through_box","cross_device_guard","not_connected",False,"collinear wires on both sides of one box must not merge nets through the device"),
 ("thick_bus","t_junction","connected",False,"stub off a 7 px bus"),
 ("dot_t","t_junction","connected",False,"dotted T"),
 ("parallel","near_parallel_no_contact","not_connected",False,"two lines 9 px apart, never touch")]

def main():
    cases = []
    for cid, page, x, y, kind, truth, short, basis in REAL:
        f = SCRATCH/FILES[page]; ink = load(str(f)); b = snap(ink, x, y)
        assert b, cid
        _, sx, sy, a = b
        cases.append({"id": cid, "origin": "real_textbook", "annotation_type": "代理标注",
            "source": {"drawing_id": page, "page_image_native_px": True, "compilation_sha256": SRC_SHA,
                       "extracted_image_sha256": hashlib.sha256(f.read_bytes()).hexdigest()},
            "split_group": f"drawing_family:{FAMILY[page]}", "manifest_split": SPLIT.get(page, "train"),
            "center_px": [sx, sy], "local_geometry": {"arm_lengths_px": a},
            "join_kind": kind, "truth_relation": truth, "short_lead": short,
            "truth_basis": basis + ("; " + BASIS_NOTE[truth] if truth == "not_connected" and kind != "dashed_linkage" else ""),
            "claim_scope": "development-only if page is a training page; "
                           "p057 is the only internal_val page" })
    for i, (name, kind, truth, short, note) in enumerate(SYN, 1):
        cases.append(make_syn(i, name, kind, truth, short, note, 20261222*100+i))
    out = {"frozen_at_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "schema": "relation truth in {connected, not_connected, uncertain}",
           "sealed_final_test_opened": False, "n_cases": len(cases), "cases": cases}
    (HERE/"frozen_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(cases))
main()
