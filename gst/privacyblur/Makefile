# Build:  make -C gst/privacyblur
# Use:    GST_PLUGIN_PATH=$(pwd)/gst/privacyblur gst-inspect-1.0 privacyblur
# Needs:  GStreamer 1.x development files (Ubuntu: libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev)
PKGS = gstreamer-1.0 gstreamer-video-1.0
CFLAGS += -O2 -fPIC -Wall $(shell pkg-config --cflags $(PKGS))
LIBS = $(shell pkg-config --libs $(PKGS))

libgstprivacyblur.so: gstprivacyblur.c
	$(CC) $(CFLAGS) -shared -o $@ $< $(LIBS)

clean:
	rm -f libgstprivacyblur.so
.PHONY: clean
