IMAGE=yubi-bond-engine

# Single command: builds the container, runs tests + demo + benchmark end-to-end
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# Same pipeline without Docker (needs: pip install -r requirements.txt)
local:
	PYTHONPATH=src python -m bondengine.run_all

test:
	PYTHONPATH=src python -m pytest -q tests
