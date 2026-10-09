# Road Crack Classification (Project 1)

**UCS668 Edge AI and Robotics: Data Centre Vision** · Thapar Institute of Engineering and Technology
Mehul Khanna (102323034) · Submitted to Dr. Shikha

A model that looks at a road photo and says **crack** or **no crack** (image classification), following Lab 3 of Module 2.

| Task | Result |
|---|---|
| (a) load data, split 80/20 in code | 1600 train / 400 test |
| (b) small CNN from scratch, 2-class last layer | 96.75% |
| (c) change epochs | 88.25% (1 epoch) → 96.75% (10 epochs) |
| (d) transfer learning: VGG16 / ResNet-18 | 99.50% / 98.50% |
| (e) fine-tuning the whole network | VGG16 collapsed to 51% at lr 1e-3; ResNet-18 **99.75%** at lr 1e-4 |

## Run
```bash
pip install -r requirements.txt
streamlit run app_project1.py
```

## Files
```
crack_lab.py          data split, CNN, transfer learning, training loop, experiments
predict.py            label one image
app_project1.py       Streamlit app (learning tabs + Beat the AI game)
make_figures.py       results -> report figures and tables
data/                 1000 crack + 1000 no-crack images
results/              results.json, fine-tuned ResNet-18
report/report_project1.pdf
```

Dataset: [Concrete & Pavement Crack Dataset](https://data.mendeley.com/datasets/429vzbgmbx/1) (CC BY 4.0).
Course material: Dr. Jhilik Bhattacharya, [UCS668](https://sites.google.com/thapar.edu/jhilikbhattacharya/).
