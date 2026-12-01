# MIMO Detector Study

![mimo-detection technical overview](docs/figure.jpg)

**Subject: Wireless Communication**

Zero-forcing, MMSE, successive cancellation, K-best and sphere detectors for multi-antenna links.

## Results
- Sphere decoder equals exhaustive maximum likelihood
- Zero-forcing matches closed-form theory within 5 %
- K-best with K = 16 is close to optimal for 4x4 QPSK and 16-QAM

User guide: [docs/User_Guide.pdf](docs/User_Guide.pdf).

## Run
```bash
pip install -r requirements.txt
python -m pytest
python experiments.py
```

## Limitations
Perfect channel knowledge, uncoded.
