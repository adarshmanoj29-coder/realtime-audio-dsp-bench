CC = gcc
CFLAGS = -O2 -Wall -Wextra -shared
TARGET = libdsp.dll

all: $(TARGET)

$(TARGET): biquad.c biquad.h
$(CC) $(CFLAGS) -o $(TARGET) biquad.c -lm

clean:
del /Q $(TARGET) 2>nul || true
