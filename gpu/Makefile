CC      := gcc
CFLAGS  := -std=c99 -Wall -Wextra -Werror -O2
LDFLAGS := -ldl -lm

TARGET  := iris_xe_benchmark
SRCS    := iris_xe_benchmark.c ../c99/fsmgdos_nvdi_metacog.c

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRCS) ../c99/fsmgdos_nvdi_metacog.h
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) $(CURDIR)

clean:
	rm -rf $(TARGET) out
