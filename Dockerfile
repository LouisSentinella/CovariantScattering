FROM pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    kymatio==0.3.0 \
    numpy==1.24.3 \
    pillow==10.0.0 \
    tqdm==4.66.1 \
    scipy==1.11.3 \
    scikit-image==0.21.0 \
    pydicom==2.4.3 \
    matplotlib

WORKDIR /workspace

CMD ["bash"]
