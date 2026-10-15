/*
 * Regular expression implementation.
 * Supports only ( | ) * + ?.  No escapes.
 * Compiles to NFA and then simulates NFA
 * using Thompson's algorithm.
 *
 * See also http://swtch.com/~rsc/regexp/ and
 * Thompson, Ken.  Regular Expression Search Algorithm,
 * Communications of the ACM 11(6) (June 1968), pp. 419-422.
 * 
 * Copyright (c) 2007 Russ Cox.
 * 
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the
 * Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute,
 * sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall
 * be included in all copies or substantial portions of the
 * Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
 * KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS
 * OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "engine.h"
#include <chrono>

static double currentSeconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
  int visualize, postfix, timerOn, simplified;
  char *fileName = NULL, *regexFile = NULL;
  parseCmdLine(argc, argv, &visualize, &postfix, &timerOn, &simplified,
               &fileName, &regexFile);
  if (regexFile || optind + 1 != argc) {
    fprintf(stderr, "Exactly one command-line regex required; -r is not implemented in source.\n");
    return 1;
  }
  char *raw = strdup(argv[optind]);
  SimpleReBuilder builder;
  simplifyRe(&raw, &builder);
  free(raw);
  char *post = re2post(builder.re);
  if (!post || !*post) {
    fprintf(stderr, "bad regexp %s\n", argv[optind]);
    _simpleReBuilder(&builder);
    return 1;
  }
  if (simplified || postfix) {
    char *clean = stringifyRegex(simplified ? builder.re : post);
    printf(simplified ? "\nSimplified Regex: %s\n" : "\nPostfix buffer: %s\n", clean);
    free(clean);
    _simpleReBuilder(&builder);
    return 0;
  }
  // The original device has exactly 100 state slots per group.
  if (!valid_state_count(post)) {
    fprintf(stderr, "Regex exceeds the source 100-state capacity.\n");
    _simpleReBuilder(&builder);
    return 1;
  }
  if (visualize) {
    State states[100], terminal = {};
    terminal.c = Match;
    terminal.id = 100;
    int count;
    State *start = build_nfa(builder.re, states, &count, &terminal);
    // Original host visualization numbers allocated states from 1 and Match
    // from 0 (the device matching graph uses zero-based state IDs instead).
    for (int i=0; i<count; ++i) states[i].id = i+1;
    terminal.id = 0;
    visualize_nfa(start);
    _simpleReBuilder(&builder);
    return 0;
  }
  if (!fileName) {
    fprintf(stderr, "Enter a file\n");
    _simpleReBuilder(&builder);
    return 1;
  }

  double startTime = currentSeconds();
  char **lines;
  int ignored;
  readFile(fileName, &lines, &ignored);
  double endReadFile = currentSeconds();
  // The source driver simplifies once for CLI validation and AGAIN after
  // reading the corpus, inside Device setup time. Do not cache the first
  // expansion or move this setup work outside its original timed region.
  _simpleReBuilder(&builder);
  raw = strdup(argv[optind]);
  simplifyRe(&raw, &builder);
  free(raw);
  size_t len = strlen(*lines);
  if (len > 0x7fffffffU) {
    fprintf(stderr, "File exceeds source int/u32 indexing capacity.\n");
    return 1;
  }
  u32 *table = (u32*)malloc((len+1)*sizeof(u32));
  if (!table) { fprintf(stderr, "Allocation failed\n"); return 1; }
  int num_lines = split_lines(*lines, len, table);
  unsigned char *result = (unsigned char*)malloc(num_lines ? num_lines : 1);
  if (!table || !result) { fprintf(stderr, "Allocation failed\n"); return 1; }
  double endSetup = currentSeconds();
  serial_match(*lines, table, num_lines, builder.re, result, NULL, NULL);
  double endKernel = currentSeconds();

  if (!timerOn)
    for (int i=0; i<num_lines; ++i)
      if (result[i]) printf("%s\n", *lines+table[i]);
  free(table); free(result); free(*lines); free(lines);
  _simpleReBuilder(&builder);
  double endTime = currentSeconds();
  if (timerOn) {
    printf("\nReadFile time %.4f \n", endReadFile-startTime);
    printf("\nDevice setup time %.4f \n", endSetup-endReadFile);
    printf("\nKernel execution Time %.4f \n", endKernel-endSetup);
    printf("\nTotal time %.4f \n\n", endTime-startTime);
  }
  return 0;
}


