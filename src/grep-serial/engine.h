#ifndef GREP_ENGINE_H
#define GREP_ENGINE_H
#include "pnfa.h"
#include <stdint.h>
bool valid_state_count(const char *post);
State *build_nfa(char *regex, State *states, int *count, State *terminal);
int split_lines(char *text, size_t len, u32 *offsets);
uint64_t trace_list(uint64_t hash, const List *list);
uint64_t trace_match(State *start, char *text);
uint64_t graph_hash(State *start, State *states, int count, State *terminal);
void serial_match(char *text, const u32 *offsets, int lines, char *regex,
                  unsigned char *result, uint64_t *traces, uint64_t *graphs);
#endif
