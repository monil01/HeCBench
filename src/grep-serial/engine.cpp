#include "engine.h"
// These source files are inline implementation includes, not independent TUs.
#include "pnfa.cpp"

bool valid_state_count(const char *post) {
  int count = 0;
  for (; *post; ++post) if (*post != CONCATENATE) ++count;
  return count > 0 && count <= 100;
}

State *build_nfa(char *regex, State *states, int *count, State *terminal) {
  char buf[BUFFER_SIZE];
  if (!pre2post(regex, buf) || !valid_state_count(buf)) {
    fprintf(stderr, "Invalid/source-capacity regex\n"); exit(1);
  }
  *count = 0;
  State *start = ppost2nfa(buf, states, count, terminal);
  if (!start) { fprintf(stderr, "NFA construction failed\n"); exit(1); }
  return start;
}

int split_lines(char *text, size_t len, u32 *offsets) {
  // Fix source's post-mutation trailing-newline test / omitted final line.
  int count = 0;
  if (!len) return 0;
  offsets[count++] = 0;
  for (size_t i=0; i<len; ++i) if (text[i] == '\n') {
    text[i] = 0;
    if (i+1 < len) offsets[count++] = (u32)(i+1);
  }
  return count;
}

uint64_t trace_list(uint64_t hash, const List *list) {
  hash = (hash ^ (unsigned)list->n)*1099511628211ULL;
  for (int i=0; i<list->n; ++i) {
    int id = list->s[i]->c == Match ? 100 : list->s[i]->id;
    hash = (hash ^ (unsigned)id)*1099511628211ULL;
  }
  return hash;
}

uint64_t trace_match(State *start, char *text) {
  List a, b;
  List *current = pstartlist(start, &a), *next = &b;
  uint64_t hash = trace_list(1469598103934665603ULL, current);
  for (; *text; ++text) {
    pstep(current, *text & 255, next);
    List *swap = current; current = next; next = swap;
    hash = trace_list(hash, current);
  }
  return hash;
}

uint64_t graph_hash(State *start, State *states, int count, State *terminal) {
  uint64_t h = (1469598103934665603ULL ^ (unsigned)start->id)*1099511628211ULL;
  for (int i=0; i<count; ++i) {
    State *s = states+i;
    int out = !s->out ? -1 : (s->out == terminal ? 100 : s->out->id);
    int out1 = !s->out1 ? -1 : (s->out1 == terminal ? 100 : s->out1->id);
    h = (h ^ (unsigned)s->c)*1099511628211ULL;
    h = (h ^ (unsigned)out)*1099511628211ULL;
    h = (h ^ (unsigned)out1)*1099511628211ULL;
  }
  return h;
}

void serial_match(char *text, const u32 *offsets, int lines, char *regex,
                  unsigned char *result, uint64_t *traces, uint64_t *graphs) {
  State terminal = {};
  terminal.c = Match;
  terminal.id = 100;
  for (int group=0; group<512; ++group) {
    // Lane 0 builds each group's private shared graph, THEN all lanes read it.
    // No cross-group graph cache; all groups execute even for short/empty input.
    State states[100];
    int count;
    State *start = build_nfa(regex, states, &count, &terminal);
    if (graphs) graphs[group] = graph_hash(start, states, count, &terminal);
    for (int lane=0; lane<160; ++lane) {
      List a, b;
      for (int i=group*160+lane; i<lines; i+=512*160) {
        result[i] = panypmatch(start, text+offsets[i], &a, &b) ? 1 : 0;
        if (traces) traces[i] = trace_match(start, text+offsets[i]);
      }
    }
  }
}
