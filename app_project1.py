"""
Project 1: Road Crack Classification, Streamlit app.
Mehul Khanna, 102323034

Run:   streamlit run app_project1.py
"""
import json
import math
import os
import random


import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


st.set_page_config(page_title="Project 1: Crack Classifier", page_icon="🛣️", layout="wide")

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF224 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])
R1 = json.load(open("results/results.json"))


@st.cache_resource
def load_classifier():
    m = models.resnet18()
    m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load("results/resnet18_finetuned.pt", map_location="cpu"))
    return m.eval()


@st.cache_data
def test_images():
    """The same 400 test images the models never trained on (same seed as crack_lab.py)."""
    files = [(f"data/{c}/{f}", i) for i, c in enumerate(["Negative", "Positive"])
             for f in sorted(os.listdir(f"data/{c}"))]
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(0)).tolist()
    return [files[i] for i in order[:400]]


def classify(img):
    with torch.no_grad():
        return torch.softmax(load_classifier()(TF224(img).unsqueeze(0)), dim=1)[0].tolist()


st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Archivo+Black&display=swap" rel="stylesheet">
<style>
.stApp, [data-testid="stHeader"] {background:#141414;}
[data-testid="stHeader"] {display:none;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp span {color:#d6d6d6; font-family:'JetBrains Mono', monospace;}
.stApp h1, .stApp h2, .stApp h3 {color:#f2f2f2; font-family:'Archivo Black', sans-serif; letter-spacing:-.5px;}
.block-container {max-width:1100px; padding-top:3rem;}
/* camera viewfinder frame */
.vf {position:fixed; width:26px; height:26px; border-color:#777; border-style:solid; z-index:999; pointer-events:none;}
.vf.tl {top:14px; left:14px; border-width:1px 0 0 1px;} .vf.tr {top:14px; right:14px; border-width:1px 1px 0 0;}
.vf.bl {bottom:14px; left:14px; border-width:0 0 1px 1px;} .vf.br {bottom:14px; right:14px; border-width:0 1px 1px 0;}
.hud {position:fixed; font-size:11px; color:#8a8a8a; z-index:999; pointer-events:none; font-family:'JetBrains Mono', monospace;}
.hud.l {top:22px; left:48px;} .hud.r {top:22px; right:48px;}
.rec {display:inline-block; width:7px; height:7px; border-radius:50%; background:#f97316; margin-right:6px; animation:blink 1.2s infinite;}
@keyframes blink {50% {opacity:.2;}}
.timer::after {content:"00:00:00"; animation:tick 60s steps(60) infinite;}
@keyframes tick {0%{content:"00:00:00"} 25%{content:"00:00:15"} 50%{content:"00:00:30"} 75%{content:"00:00:45"} 100%{content:"00:01:00"}}
.cross {position:fixed; left:50%; top:50%; width:22px; height:22px; transform:translate(-50%,-50%); z-index:0; pointer-events:none; opacity:.25;}
.cross::before, .cross::after {content:""; position:absolute; background:#aaa;}
.cross::before {left:50%; top:0; width:1px; height:100%;} .cross::after {top:50%; left:0; height:1px; width:100%;}
/* hero */
.hero1 {text-align:center; padding:60px 0 40px 0; animation:rise 1.2s ease-out both;}
.hero1 .tag {font-size:12px; color:#8a8a8a; letter-spacing:3px;}
.hero1 h1 {font-size:clamp(2rem, 8vw, 4.6rem); line-height:1; margin:14px 0; color:#f2f2f2;}
.hero1 p {color:#9a9a9a; font-size:13px;}
@keyframes rise {from {opacity:0; transform:translateY(40px); filter:blur(6px);} to {opacity:1; transform:none; filter:none;}}
/* every block fades and slides in while scrolling */
[data-testid="stElementContainer"], [data-testid="stHorizontalBlock"] {
  animation:reveal linear both; animation-timeline:view(); animation-range:entry 0% cover 25%;}
@keyframes reveal {from {opacity:0; transform:translateY(50px) scale(.98); filter:blur(4px);} to {opacity:1; transform:none; filter:none;}}
/* tabs, cards, code */
[data-baseweb="tab-list"] {gap:6px; border-bottom:1px solid #2a2a2a;}
[data-baseweb="tab"] {font-family:'JetBrains Mono', monospace; font-size:12px; color:#9a9a9a;}
[aria-selected="true"] {color:#f97316 !important;}
[data-testid="stMetric"] {background:#1c1c1c; border:1px solid #2a2a2a; border-radius:4px; padding:12px 14px;}
[data-testid="stMetricValue"] {color:#f2f2f2;}
.stCode, pre {background:#1c1c1c !important;}
[data-testid="stTable"] table {background:#1c1c1c;}
</style>
<div class="vf tl"></div><div class="vf tr"></div><div class="vf bl"></div><div class="vf br"></div>
<div class="hud l">PROJECT_01 · 1024×768</div>
<div class="hud r"><span class="rec"></span><span class="timer"></span></div>
<div class="cross"></div>
<div class="hero1"><div class="tag">UCS668 · EDGE AI AND ROBOTICS · MEHUL KHANNA · 102323034</div>
<h1>IS THERE<br>A CRACK?</h1>
<p>Project 01 · road crack classification · CNN · VGG16 · ResNet-18 · scroll ↓</p></div>
""", unsafe_allow_html=True)

tabs = st.tabs(["1 · Summary", "2 · Data", "3 · CNN", "4 · Training math", "5 · Transfer learning",
                "6 · 🎮 Beat the AI"])

# ------------------------------------------------------------------ 1 START
with tabs[0]:
    st.header("Project summary")
    st.markdown("""
**Road Crack Classification** · UCS668 Edge AI and Robotics: Data Centre Vision · Module 2, Lab 3 · Mehul Khanna (102323034)

#### The problem
Cracks are the **first sign** a road is getting damaged. Found early, repair is cheap; otherwise they become potholes.
Roads are checked **by eye, which is slow**. I trained a model that looks at a road photo and answers one question:
**is there a crack, yes or no?** One answer for the whole photo is called **classification**.

#### The data
I used the **Concrete & Pavement Crack Dataset**: **2000 photos**, 1000 with cracks and 1000 without, in two folders.
**ImageFolder** turns the folder names into labels. The dataset had no train/test folders, so I **split it in code**:
**1600 for training** and **400 hidden for testing**, with a fixed seed so every model is tested on the same photos.
Each photo is **resized**, turned into numbers between 0 and 1, and **normalised**.

#### Approach 1: CNN from scratch
A **CNN** slides small **3×3 filters** over the image to find patterns like **edges and thin dark lines**, which is what a crack is.
My network has two convolution layers with **ReLU** and **max-pooling**, then fully connected layers
(32 → 30 → 15 → 13, so **64 × 13 × 13 = 10,816** numbers). The course example had 10 outputs; I **changed the last layer to 2**.
Training: guess → **cross-entropy loss** → **backpropagation** → **Adam** updates the weights.

#### Effect of epochs
One epoch = all 1600 training photos once. Accuracy went from **88% after 1 epoch to 96.75% after 10**.
The loss fell steadily; accuracy zig-zagged a little because the test set is small (1 photo = 0.25%).

#### Approach 2: Transfer learning
**VGG16** and **ResNet-18** are already trained on **over a million ImageNet photos**. I **froze** them, **replaced the last layer**
(1000 classes → 2) and trained **only that layer**: about 1,000 weights for ResNet-18.
In 3 epochs **VGG16 reached 99.5%** and **ResNet-18 98.5%**, beating my scratch CNN after one epoch.

#### Approach 3: Fine-tuning, and my finding
I then **unfroze the whole network**. At the lab's learning rate (0.001), ResNet-18 rose to 99%, but **VGG16 broke**:
it called every photo a crack and fell to **51%**. The big steps **destroyed what it had learned**.
With a **10× smaller learning rate (0.0001)**, VGG16 recovered to 99.5% and **ResNet-18 reached 99.75%**, the best result
(1 mistake in 400). ResNet survives better thanks to **BatchNorm** and **skip connections**. Lesson: **fine-tune gently**.

#### Demo
In **🎮 Beat the AI** a test photo appears, I guess crack or no crack, the model guesses too, and the app keeps score.

#### Conclusion
Pretrained models work **much better than starting from zero**, transfer learning needs very little training, and
fine-tuning needs a **small learning rate**. ResNet-18 is the best choice: most accurate and **12× smaller** than VGG16.
Limitation: classification says **if** there is a crack, not **where**. That is what my Project 2 does.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Scratch CNN", f"{R1['scratch']['final_test_acc']:.2f}%")
    c2.metric("VGG16 transfer", f"{R1['vgg16_transfer']['final_test_acc']:.2f}%")
    c3.metric("ResNet-18 fine-tuned", f"{R1['resnet18_finetune_lr1e-4']['final_test_acc']:.2f}%")

# ------------------------------------------------------------------ 2 DATA
with tabs[1]:
    st.header("Step 1: load and split the data (task a)")
    st.markdown("""
- Dataset: **Concrete & Pavement Crack Dataset** (Mendeley, CC BY 4.0). Two folders, `Positive` (crack)
  and `Negative` (no crack). We use **1000 + 1000** images.
- `ImageFolder` turns **folder names into labels**, sorted A→Z: `Negative = 0`, `Positive = 1`.
- There are **no train/test folders**, so we split in code: **80% train (1600), 20% test (400)**,
  with a fixed seed, so every model is tested on the same 400 images.
""")
    st.code("""full = ImageFolder("data", transform=transform)          # folder name = label
order = torch.randperm(len(full), generator=torch.Generator().manual_seed(0))
test_set  = Subset(full, order[:400].tolist())            # 20 %
train_set = Subset(full, order[400:].tolist())            # 80 %
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)""", language="python")
    path, label = random.Random(st.session_state.get("seed_d", 0)).choice(test_images())
    if st.button("Show another image"):
        st.session_state.seed_d = random.randint(0, 10**6)
        st.rerun()
    img = Image.open(path).convert("RGB")
    a, b, c = st.columns(3)
    a.image(img, caption=f"original {img.size[0]}x{img.size[1]}, label = {label} "
                         f"({'crack' if label else 'no crack'})", width="stretch")
    b.image(img.resize((32, 32)).resize((224, 224), Image.NEAREST),
            caption="what the scratch CNN sees: 32x32", width="stretch")
    c.image(img.resize((224, 224)), caption="what VGG/ResNet see: 224x224", width="stretch")
    t = transforms.ToTensor()(img.resize((224, 224)))
    st.markdown(f"""
**Transform, step by step**
1. `Resize((224,224))`: ImageNet models were trained on 224×224.
2. `ToTensor()`: shape becomes **3×224×224**, pixels go from 0–255 to **0–1**
   (this image: red channel mean = {t[0].mean():.3f}).
3. `Normalize(mean, std)`: `x' = (x − mean) / std` with ImageNet mean (0.485, 0.456, 0.406)
   and std (0.229, 0.224, 0.225). Red mean becomes {(t[0].mean() - 0.485) / 0.229:.3f}.
   Pretrained models expect inputs on this scale.
""")

# ------------------------------------------------------------------ 3 CNN
with tabs[2]:
    st.header("Step 2: the CNN from scratch (task b)")
    st.markdown("**Output size of a conv layer:** `O = (N − k + 2p) / s + 1`. Try it:")
    a, b, c, d = st.columns(4)
    N = a.number_input("input size N", 8, 512, 32)
    k = b.number_input("kernel k", 1, 11, 3)
    p = c.number_input("padding p", 0, 5, 0)
    s = d.number_input("stride s", 1, 4, 1)
    o = (N - k + 2 * p) // s + 1
    st.success(f"O = ({N} − {k} + 2·{p}) / {s} + 1 = **{o}**")
    st.markdown("""
**Our network, layer by layer (32×32 input):**

| Layer | Output shape | Why | Parameters |
|---|---|---|---|
| input | 3×32×32 | RGB image | 0 |
| Conv2d(3,32,3) + ReLU | 32×30×30 | 32−3+1 = 30 | 3·9·32+32 = 896 |
| MaxPool2d(2) | 32×15×15 | 30/2 | 0 |
| Conv2d(32,64,3) + ReLU | 64×13×13 | 15−3+1 = 13 | 32·9·64+64 = 18,496 |
| Flatten | 10,816 | 64·13·13 | 0 |
| Linear(10816,1024) + ReLU | 1024 | | 11,076,608 |
| Linear(1024,128) + ReLU | 128 | | 131,200 |
| **Linear(128, 2)** | **2** | **one score per class (was 10 in the course code)** | 258 |
| **total** | | | **11,227,458** |

- **Conv**: a 3×3 filter slides over the image; each filter learns one pattern (an edge, a thin dark line).
- **ReLU** = max(0, z): adds non-linearity. Without it, stacked layers collapse into one linear layer.
- **MaxPool**: keeps the biggest value in each 2×2 block. Halves the size, tolerates small shifts.
- **Linear**: y = Wx + b. Parameters = inputs × outputs + outputs.
""")
    st.code("""nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
nn.Conv2d(32, 64, 3), nn.ReLU(), nn.Flatten(),
nn.Linear(64 * 13 * 13, 1024), nn.ReLU(),
nn.Linear(1024, 128), nn.ReLU(),
nn.Linear(128, 2)            # 2 classes: crack / no crack""", language="python")

# ------------------------------------------------------------------ 4 TRAINING
with tabs[3]:
    st.header("Step 3: how the network learns")
    st.markdown("""
`examples → prediction → error (loss) → adjust weights → better predictions`
(the Module 2 idea: like teaching a child with feedback).
""")
    st.subheader("Softmax + cross-entropy: move the sliders")
    a, b = st.columns(2)
    z0 = a.slider("score for 'no crack' (z0)", -5.0, 5.0, 0.5, 0.1)
    z1 = a.slider("score for 'crack' (z1)", -5.0, 5.0, 2.0, 0.1)
    truth = a.radio("true label", ["crack", "no crack"], horizontal=True)
    p1 = math.exp(z1) / (math.exp(z0) + math.exp(z1))
    p_true = p1 if truth == "crack" else 1 - p1
    b.latex(r"p_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \qquad L = -\log p_{true}")
    b.metric("P(crack)", f"{p1:.3f}")
    b.metric("loss L", f"{-math.log(p_true):.3f}")
    b.caption("Right and confident → loss near 0. Wrong and confident → big loss. "
              "Gradient wrt the scores = p − truth.")
    st.subheader("The 5-line training loop (unchanged in every experiment)")
    st.code("""for images, labels in train_loader:      # one batch of 16 images
    optimizer.zero_grad()                # 1. clear old gradients
    outputs = model(images)              # 2. forward pass → scores (logits)
    loss = criterion(outputs, labels)    # 3. CrossEntropyLoss: how wrong?
    loss.backward()                      # 4. backprop: gradient of loss for every weight
    optimizer.step()                     # 5. Adam: w ← w − lr · (smoothed gradient)""",
            language="python")
    st.markdown("""
- **Gradient descent**: `w ← w − lr · ∂L/∂w`, a small step downhill. **lr = 0.001**.
- **Adam** = gradient descent + momentum + a separate step size for each weight.
- **Batch** 16 images · **iteration** = 1 update · **epoch** = all 1600 images once = **100 iterations**.
""")
    st.subheader("Task c: effect of the number of epochs (real results)")
    h = R1["scratch"]["history"]
    st.line_chart({"test accuracy %": [x["test_acc"] for x in h]}, x_label="epoch − 1")
    st.line_chart({"training loss": [x["loss"] for x in h]}, x_label="epoch − 1")
    st.info(f"1 epoch: {h[0]['test_acc']}% → 10 epochs: {h[-1]['test_acc']}%. Loss falls steadily; "
            "accuracy zig-zags because 1 test image = 0.25% and lr 0.001 takes noisy steps.")

# ------------------------------------------------------------------ 5 TRANSFER
with tabs[4]:
    st.header("Step 4: transfer learning (task d) and fine-tuning (task e)")
    st.markdown("""
VGG16 and ResNet-18 already learned edges and textures from **1.28 million ImageNet images**.
We keep that knowledge and only replace the last layer.
""")
    st.code("""model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)   # pretrained
for p in model.parameters():
    p.requires_grad = False          # FREEZE: no gradients, never updated
model.fc = nn.Linear(512, 2)         # new last layer (VGG16: model.classifier[6] = nn.Linear(4096, 2))

# fine-tuning (task e): unfreeze everything and keep training
for p in model.parameters():
    p.requires_grad = True""", language="python")
    names = {"scratch": "Scratch CNN", "vgg16_transfer": "VGG16 transfer (frozen)",
             "resnet18_transfer": "ResNet-18 transfer (frozen)",
             "vgg16_finetune": "VGG16 fine-tune, lr 1e-3", "resnet18_finetune": "ResNet-18 fine-tune, lr 1e-3",
             "vgg16_finetune_lr1e-4": "VGG16 fine-tune, lr 1e-4 (extra)",
             "resnet18_finetune_lr1e-4": "ResNet-18 fine-tune, lr 1e-4 (extra)"}
    st.table([{"run": names[k], "epochs": R1[k]["epochs"],
               "trainable weights": f"{R1[k]['trainable_params']:,}",
               "total weights": f"{R1[k]['total_params']:,}",
               "test accuracy %": R1[k]["final_test_acc"]} for k in names])
    st.markdown("""
**Key points:**
1. Frozen pretrained models beat the scratch CNN after **one** epoch, training only ~1,000–8,000 weights.
2. **VGG16 fine-tuned at lr 0.001 collapsed to ~50%**: it predicted "crack" for every image and its loss
   stayed at ≈ 0.69 = ln 2 (pure guessing). Big steps on 134 M weights destroyed the pretrained features.
3. With lr **0.0001** both recovered; **ResNet-18 reached 99.75%** (1 mistake in 400).
4. ResNet-18 survives better: **BatchNorm** keeps values stable and **skip connections**
   (`y = F(x) + x`) give gradients a direct path back.
5. ResNet-18 is 12× smaller than VGG16 (45 MB vs 528 MB): better for **edge** devices.
""")

# ------------------------------------------------------------------ 6 GAME
with tabs[5]:
    st.header("🎮 Beat the AI: crack or no crack?")
    st.caption("Images come from the 400 test images the AI never trained on.")
    if "game" not in st.session_state:
        st.session_state.game = {"you": 0, "ai": 0, "rounds": 0, "idx": random.randrange(400), "done": False}
    g = st.session_state.game
    path, label = test_images()[g["idx"]]
    img = Image.open(path).convert("RGB")
    a, b = st.columns([1, 1])
    a.image(img, width=320)
    with b:
        st.metric("Score: you vs AI", f"{g['you']} : {g['ai']}", help=f"{g['rounds']} rounds")
        if not g["done"]:
            guess = st.radio("Your answer", ["crack", "no crack"], horizontal=True, index=None)
            if st.button("Lock in", disabled=guess is None):
                probs = classify(img)
                ai = int(probs[1] > probs[0])
                g["you"] += int((guess == "crack") == bool(label))
                g["ai"] += int(ai == label)
                g["rounds"] += 1
                g["done"] = True
                g["last"] = (guess, ai, probs)
                st.rerun()
        else:
            guess, ai, probs = g["last"]
            st.write(f"**Truth:** {'crack' if label else 'no crack'}")
            st.write(f"**You:** {guess} {'✅' if (guess == 'crack') == bool(label) else '❌'}")
            st.write(f"**AI:** {'crack' if ai else 'no crack'} ({100 * max(probs):.1f}% sure) "
                     f"{'✅' if ai == label else '❌'}")
            if st.button("Next image"):
                g["idx"], g["done"] = random.randrange(400), False
                st.rerun()
    st.caption("Behind the scenes: ResNet-18 → 2 scores → softmax → the bigger probability wins.")
