CC = gcc
CFLAGS = -O2 -Wall -Wextra

ifeq ($(OS),Windows_NT)
  TARGET = libdsp.dll
  RM = del /Q
else
  TARGET = libdsp.so
  CFLAGS += -fPIC
  RM = rm -f
endif

all: $(TARGET)

$(TARGET): biquad.c biquad.h
	$(CC) $(CFLAGS) -shared -o $@ biquad.c -lm

clean:
	-$(RM) $(TARGET)