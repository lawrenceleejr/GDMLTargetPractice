# Overlay: the published GDMLTP Geant4 image with THIS checkout's g4sim and
# gdmltp rebuilt on top. Lets the study run before :main is republished.
#   docker build -f studies/maia_nozzle/overlay.Dockerfile -t gdmltp-nozzle .
ARG BASE=ghcr.io/lawrenceleejr/gdmltargetpractice:main
FROM ${BASE}
COPY g4sim/ /app/g4sim/
RUN cd /app/build && cmake /app/g4sim/ -DCMAKE_BUILD_TYPE=Release && cmake --build . -j"$(nproc)"
COPY gdmltp/ /app/pysrc/gdmltp/
RUN python3 -m pip install --no-cache-dir --no-deps --no-build-isolation "/app/pysrc"
