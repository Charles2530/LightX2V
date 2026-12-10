"""Create the fixed 6 T2AV / 5 I2AV / 5 FL2AV evaluation set once."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
SOURCE = Path("/mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101")
CLAP = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs")
ASSETS = WORK / "eval/inputs"


def main():
    target = WORK / "eval_set.json"
    if target.exists():
        manifest = json.loads(target.read_text())
        for row in manifest["prompts"]:
            for item in row["inputs"].values():
                p = ROOT / item["path"]
                assert hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"], p
        print("Existing frozen evaluation set verified; unchanged")
        return
    ASSETS.mkdir(exist_ok=True)
    generated = {}
    paths = {"ship": WORK / "P1/HHHH/measured_0.mp4", "bakery": WORK / "P2/HHHH/measured_0.mp4", "ramen": WORK / "P5/HHHH/measured_0.mp4"}
    for name, path in paths.items():
        for side in ["first", "last"]:
            dst = ASSETS / f"{name}_{side}.png"
            args = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "select=eq(n\\,0)"] if side == "first" else ["ffmpeg", "-v", "error", "-sseof", "-0.06", "-i", str(path)]
            subprocess.run(args + ["-frames:v", "1", "-update", "1", "-y", str(dst)], check=True)
            generated[name + "_" + side] = dst
    rows = []

    def add(pid, task, category, prompt, image=None, last=None, source="authored for evaluation"):
        images = {}
        for key, path in [("image_path", image), ("last_frame_path", last)]:
            if path:
                path = Path(path)
                images[key] = {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        rows.append(
            {
                "id": pid,
                "task": task,
                "categories": category,
                "prompt": prompt.strip(),
                "num_frames": {"t2av": 243, "i2av": 192, "fl2av": 124}[task],
                "size": [768, 1344],
                "inputs": images,
                "source": source,
            }
        )

    p1 = (SOURCE / "prompts/01_starship_t2va.txt").read_text()
    p2 = (SOURCE / "prompts/02_bakery_t2va.txt").read_text()
    p5 = (SOURCE / "prompts/05_ramen_i2va.txt").read_text()
    add("T01_P1", "t2av", ["motion", "music"], p1, source="previous official P1 prompt, verbatim")
    add("T02_P2", "t2av", ["texture", "multiple_people", "environment"], p2, source="previous official P2 prompt, verbatim")
    add(
        "T03_FACE",
        "t2av",
        ["face_speech"],
        'A locked-off medium close-up of an adult woman in a quiet office. Her face and mouth are clearly visible. She smiles and says, "Good morning. The meeting starts at nine." Natural lip motion, steady identity, realistic skin and hair. Only clear speech and faint room ambience; no music, no cuts.',
    )
    add(
        "T04_TEXT",
        "t2av",
        ["text", "environment"],
        'A steady nighttime street shot of a small cafe with a glowing sign that reads "MOON CAFE". Rain beads on the window, reflections shimmer on the pavement and a small hanging sign moves gently in the wind. Keep the letters readable. Rain and light street ambience, no speech or music.',
    )
    add(
        "T05_FUR",
        "t2av",
        ["texture", "motion"],
        "A red fox with detailed fur walks across a mossy forest floor covered in fern leaves. The camera slowly tracks sideways at ground level. Sunlight passes through fine leaves. Consistent anatomy and smooth motion, no cuts. Soft footfalls, rustling leaves and birds, no music or speech.",
    )
    add(
        "T06_CONCERT",
        "t2av",
        ["multiple_people", "music", "motion"],
        "A wide concert-hall shot of three adult musicians playing violin, cello and piano together. The camera moves slowly toward the stage. Hands follow the musical gestures, stable faces and instruments, no cuts. A continuous gentle chamber music performance with natural hall reverberation, no narration.",
    )
    add("I01_P5", "i2av", ["multiple_people", "face_speech", "environment"], p5, SOURCE / "sources/ramen_first.png", source="previous official P5 prompt and first frame")
    add(
        "I02_FACE",
        "i2av",
        ["face_speech", "texture"],
        'The adult woman in the reference image looks toward the camera and says, "Welcome back. It is a beautiful day." Preserve her identity, clothing and background. Natural blinking and lip motion, subtle hair movement, locked camera, no cuts. Clear speech with quiet room tone, no music.',
        ROOT / "assets/inputs/imgs/woman.jpeg",
    )
    add(
        "I03_ANIMAL",
        "i2av",
        ["texture", "motion"],
        "The snake in the reference image slowly moves its head and body while its scales remain crisp and its anatomy consistent. Keep the same setting and a steady camera. Soft rustling and natural environmental sound, no people, no speech, no music.",
        ROOT / "assets/inputs/imgs/snake.png",
    )
    add(
        "I04_BAKERY",
        "i2av",
        ["texture", "multiple_people", "text"],
        "Continue the bakery scene in the reference image. Staff arrange pastries as the camera gently slides sideways; preserve the room layout, faces, utensils, labels and fine bread texture. Natural shop ambience and quiet conversation, no music, no cuts.",
        generated["bakery_first"],
    )
    add(
        "I05_SHIP",
        "i2av",
        ["motion", "music"],
        "Continue the starship scene in the reference image. Ships move smoothly through space as the camera tracks them, preserving the designs, stars and lighting. Detailed hull texture. Deep engine rumble and a cinematic musical bed, no speech, no cuts.",
        generated["ship_first"],
    )
    add(
        "F01_CLAP",
        "fl2av",
        ["motion", "environment"],
        (CLAP / "prompt.txt").read_text(),
        CLAP / "first_frame.png",
        CLAP / "last_frame.png",
        source="fixed previous FL2AV clap references; evaluation seeds are now 0,1,2",
    )
    add(
        "F02_RAMEN",
        "fl2av",
        ["multiple_people", "face_speech"],
        "A continuous shot of the family having ramen dinner shown in the reference frames. Preserve each person, table layout and bowl. Natural eating gestures and quiet conversation with clinking dishes. Move smoothly from the first image to the last, no cuts, no music.",
        generated["ramen_first"],
        generated["ramen_last"],
        source="reference endpoints extracted from previous P5 HHHH, not a real-video dataset",
    )
    add(
        "F03_BAKERY",
        "fl2av",
        ["texture", "multiple_people", "text"],
        "A continuous shot inside the bakery shown in the reference frames. Preserve staff identity, bread texture, signs and room geometry. Staff arrange bread and continue their work, with faint conversation and ceramic clinks. Smoothly connect both reference frames, no cuts or music.",
        generated["bakery_first"],
        generated["bakery_last"],
        source="reference endpoints extracted from previous P2 HHHH",
    )
    add(
        "F04_SHIP",
        "fl2av",
        ["motion", "music"],
        "Continue the fleet movement from the first reference frame to the last. Preserve ship geometry and lighting, smooth camera and ship motion through a starfield, no cuts. Engine rumble and a low cinematic musical score, no dialogue.",
        generated["ship_first"],
        generated["ship_last"],
        source="reference endpoints extracted from previous P1 HHHH",
    )
    add(
        "F05_STATIC_FACE",
        "fl2av",
        ["face_speech", "texture"],
        'An adult woman matching the reference portrait says, "Thank you for coming. See you soon." Her face stays clearly visible and her identity, outfit and setting remain consistent. She finishes in the starting pose shown in the final reference. Locked camera, no cuts; clear speech, quiet ambience, no music.',
        ROOT / "assets/inputs/imgs/woman.jpeg",
        ROOT / "assets/inputs/imgs/woman.jpeg",
        source="same portrait at both endpoints; return-to-pose control",
    )
    manifest = {
        "schema_version": 1,
        "frozen": True,
        "seeds": [0, 1, 2],
        "fps": 24,
        "model": "MiniMax-H3 Turbo-SLA",
        "task_counts": {"t2av": 6, "i2av": 5, "fl2av": 5},
        "notes": [
            "P1/P2/P5 retain prior prompts; other prompts are authored evaluation inputs.",
            "Generated endpoints are disclosed per item. No new model-generated images required.",
            "Training prompts must be disjoint; do not silently edit this file after runs start.",
        ],
        "prompts": rows,
    }
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("Frozen", target, len(rows), "prompts x", len(manifest["seeds"]), "seeds")


if __name__ == "__main__":
    main()
