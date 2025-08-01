


# 🧠 Multiclass Image Classifier using PyTorch

This project implements a multiclass image classifier using a custom PyTorch `Dataset` class (`Multiclass_dataclass`). It supports training and validating a convolutional neural network (CNN) on a labeled image dataset.

## 📁 Project Structure

```
├── data/
│   ├── train/
│   ├── val/
│   └── labels.csv
├── model.py
├── train.py
├── dataset.py
├── README.md
```

* `data/train/` & `data/val/`: Folders containing training and validation images.
* `labels.csv`: CSV file where each row contains an image filename and one-hot encoded label.
* `model.py`: CNN model definition.
* `train.py`: Training and validation loops.
* `dataset.py`: Contains `Multiclass_dataclass` PyTorch Dataset class.

---

## 🏗️ Dataset Format

* **CSV Format (labels.csv):**

  ```
  filename,class1,class2,class3,...
  img001.jpg,0,1,0,...
  img002.jpg,1,0,0,...
  ```

* **Images Folder:**

  * Ensure all image paths in the CSV exist in `img_dir` passed to `Multiclass_dataclass`.

---

## 🧾 Requirements

Install dependencies using:

```bash
pip install torch torchvision pandas numpy pillow
```

---

## 🧩 Dataset Class

`Multiclass_dataclass` loads images and extracts labels from one-hot encoding:

```python
image = Image.open(os.path.join(self.img_dir, image_name))
label = row[1:].astype(int).argmax()  # Converts one-hot to class index
```

---

## 🚀 Training

```bash
python train.py
```

### Inside `train.py`, ensure:

```python
train_dataset = Multiclass_dataclass(csv_file='data/labels.csv', img_dir='data/train', transform=transform)
val_dataset = Multiclass_dataclass(csv_file='data/labels.csv', img_dir='data/val', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs)
```

---

## 📈 Output

Training and validation accuracy and loss will be printed after each epoch.

```
Epoch [5000], Loss: 0.3432, Train Accuracy: 91.45%
Validation Accuracy: 88.60%, Validation Loss: 0.2123
```

---

## 🛠️ Troubleshooting

* **TypeError: `__init__()` missing 1 required positional argument: 'img\_dir'**
  Make sure you pass `img_dir` when instantiating the dataset.

* **FileNotFoundError:**
  Check if images exist in the given path from CSV and `img_dir`.

---

## 📬 Feedback

PRs and suggestions are welcome! Improve the classifier, add metrics, or plug in data augmentation for bonus cool points 🎯.

---

