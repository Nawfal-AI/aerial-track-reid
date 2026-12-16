.PHONY: install test demo hardware labdemo summarize gst gst-test clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

demo:
	python -m aerialtrack demo

hardware:
	python -m edgebench hardware

labdemo:
	python -m aerialtrack labdemo

summarize:
	python -m aerialtrack summarize

gst:
	make -C gst/privacyblur

gst-test: gst
	GST_PLUGIN_PATH=$(CURDIR)/gst/privacyblur python -m pytest -q tests/test_gst_privacyblur.py tests/test_gstream.py tests/test_gst_script.py

clean:
	make -C gst/privacyblur clean
