FROM ubuntu:24.04
RUN apt-get update && apt-get install -y blender python3 python3-venv git git-lfs nodejs npm ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -r requirements.txt
ENV PATH=/opt/venv/bin:$PATH
RUN npm install -g @gltf-transform/cli && npm install --no-save gltf-validator
# Verify Blender >=4 and KTX-Software on host before production.
COPY . .
CMD ["python","-m","unittest","discover","-s","tests","-v"]
