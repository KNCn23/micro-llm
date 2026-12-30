# The flags matter: -ffp-contract=off keeps float math identical to the
# NumPy reference (no fused multiply-add). Never add -ffast-math.
CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off
LDLIBS  ?= -lm

micro_llm: main.c micro_llm.c micro_llm.h
	$(CC) $(CFLAGS) -o $@ main.c micro_llm.c $(LDLIBS)

run: micro_llm
	./micro_llm generate ../models/model_int8.mllm -p "Once upon a time" -n 120

clean:
	rm -f micro_llm micro_llm.exe

.PHONY: run clean
