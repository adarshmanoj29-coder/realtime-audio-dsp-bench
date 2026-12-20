CC = gcc
CFLAGS = -O2 -Wall -Wextra

ifeq ($(OS),Windows_NT)
  TARGET = libaec.dll
  RM = del /Q
else
  TARGET = libaec.so
  CFLAGS += -fPIC
  RM = rm -f
endif

all: $(TARGET)

$(TARGET): nlms_aec.c nlms_aec.h
	$(CC) $(CFLAGS) -shared -o $@ nlms_aec.c

clean:
	-$(RM) $(TARGET)
