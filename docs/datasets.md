# Faurge V3 Data Inventory & Semantic Mapping

## 📂 Core Datasets (Mounted as Kaggle Input)
| Dataset | Path | Use Case |
| :--- | :--- | :--- |
| **VCTK** | `/kaggle/input/vctk-corpus/wav48` | Diverse speaker/accent baseline. |
| **LJSpeech** | `/kaggle/input/ljspeech/` | Single-speaker high-fidelity baseline. |
| **DAPS** | `/kaggle/input/daps-audio-corpus/daps` | Real-world device/room parallel corpus. |
| **MIT IR** | `/kaggle/input/mit-mcdermott-irs/` | Environmental target responses. |

---

## 🎙️ Speaker Semantic Mapping (CLAP Conditioning)
*The following descriptions will be injected into Input 1 ($c_{scene}$) to condition the CLAP text encoder.*

### VCTK Corpus Mapping
* **p225**: slightly rough female voice
* **p226**: normal voice
* **p228**: smooth female voice
* **p232**: deep male voice
* **p233**: very smooth female voice
* **p234**: slightly rough female voice
* **p236**: high pitched female voice
* **p237**: deep, resonant male voice with a smooth texture and slight vocal grit
* **p238**: average timbre with terminal rasp at the end of words
* **p240**: high, smooth female voice
* **p241**: slightly smooth male voice
* **p246**: smooth male voice
* **p247**: high-pitched male voice
* **p249**: smooth female voice with a sight terminal rasp
* **p254**: deep male voice
* **p255**: high male voice, smooth
* **p256**: low pitched male voice
* **p257**: feminine female voice
* **p269**: smooth female voice

### LJSpeech Mapping
* **Single Speaker**: high-pitched sibilant female voice

---

## 📱 DAPS Environmental Metadata
*Format: `[speaker]_[script]_[device]_[room].wav`*

### Capture Devices
* **ipad**: Stand-mounted (Simulated handheld). Available in all rooms.
* **ipadflat**: Table-mounted flat. Available in 2 rooms.
* **iphone**: iPhone 5S stand-mounted. Available in 3 rooms.

### Room Characteristics
* **office1**: High reverberation office.
* **office2**: Low reverberation office.
* **confroom1**: Small conference room.
* **confroom2**: Large conference room.
* **livingroom1**: Reverberant; contains occasional external traffic noise.
* **bedroom1**: Contains occasional external traffic noise.
* **balcony1**: Stress-test environment; heavy external traffic noise.

---