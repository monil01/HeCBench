#include "engine.h"
#include "source_cpu.h"
#include "pnfa.cpp"
#include <regex.h>
#include <string>
#include <vector>
#include <fstream>
#include <iterator>
#include <limits.h>

static unsigned long long checks, characters, state_entries, lines_checked;
static void require(bool ok, const char *what) {
  ++checks;
  if (!ok) { fprintf(stderr, "FAIL %s after %llu checks\n", what, checks); exit(1); }
}
static const char *patterns[] = {
  "ROMEO", "JULIET", "ROMEO|JULIET", "R+", "R*", "R", "R+R*", "R*R+",
  "RR+", "RR*", "R+|J+", "(R|J)ULIET", "R*", "R..EO", "R..EO|...IET", "R..*",
  "[a-b]", "[q-s]", "[0-9]", "\\?", "\\|", "\\+", "\\*", "\\.", "\\.\\?\\|\\+\\*",
  ".*\\?", "t*hi.\\?", ".*"
};

static int id(State *s) { return !s ? -1 : (s->c == Match ? 100 : s->id); }
static void same_list(const List *a, const List *b) {
  require(a->n == b->n, "source ordered active-state count");
  for (int i=0; i<a->n; ++i) {
    require(id(a->s[i]) == id(b->s[i]) && a->s[i]->c == b->s[i]->c,
            "source ordered active-state identity and opcode");
    ++state_entries;
  }
}

// Deliberately separate literal source steps, not production called as oracle.
// Production traces link the full lane execution to the exact lockstep check.
static uint64_t check_trace(State *production, State *source, char *text, int *matched) {
  List pa, pb, sa, sb;
  List *p = pstartlist(production, &pa), *pn = &pb;
  List *s = SourceCPU::pstartlist(source, &sa), *sn = &sb;
  same_list(p, s);
  uint64_t h = trace_list(1469598103934665603ULL, s);
  for (; *text; ++text) {
    pstep(p, *text & 255, pn);
    SourceCPU::pstep(s, *text & 255, sn);
    List *swap = p; p = pn; pn = swap;
    swap = s; s = sn; sn = swap;
    same_list(p, s);
    h = trace_list(h, s);
    ++characters;
  }
  *matched = SourceCPU::ispmatch(s);
  return h;
}

static std::string load(const char *path) {
  std::ifstream f(path, std::ios::binary);
  require(bool(f), "authentic input present");
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static void corpus_case(const std::string &original, const char *pattern, bool literal_source=true,
                        const char *posix_pattern=NULL) {
  char *raw = strdup(pattern);
  SimpleReBuilder builder;
  simplifyRe(&raw, &builder); free(raw);
  char postfix[BUFFER_SIZE];
  require(SourceCPU::pre2post(builder.re, postfix) != NULL, "literal source parser valid");
  require(valid_state_count(postfix), "source state capacity");
  State ps[100], ss[100], pt = {}, st = {};
  pt.c = st.c = Match; pt.id = st.id = 100;
  int np = 0, ns = 0;
  State *p = build_nfa(builder.re, ps, &np, &pt);
  State *s = SourceCPU::ppost2nfa(postfix, ss, &ns, &st);
  require(np == ns && id(p) == id(s), "source NFA state count/start");
  for (int i=0; i<np; ++i)
    require(ps[i].c == ss[i].c && id(ps[i].out) == id(ss[i].out) &&
            id(ps[i].out1) == id(ss[i].out1), "exact source NFA graph fields");

  std::vector<char> text(original.begin(), original.end()); text.push_back(0);
  std::vector<u32> offsets(original.size()+1);
  int count = split_lines(text.data(), original.size(), offsets.data());
  // Independent byte scan, including every empty and final unterminated line.
  size_t position = 0;
  int expected_count = 0;
  while (position < original.size()) {
    require(expected_count < count && offsets[expected_count] == position, "exact independent line offset");
    size_t end = original.find('\n', position);
    if (end == std::string::npos) end = original.size();
    require(strlen(text.data()+position) == end-position, "independent line length/termination");
    position = end == original.size() ? end : end+1;
    ++expected_count;
  }
  require(count == expected_count, "exact independent line count");
  std::vector<unsigned char> result(count+2, 0xa5);
  std::vector<uint64_t> traces(count+2, 0);
  uint64_t graphs[512];
  serial_match(text.data(), offsets.data(), count, builder.re,
               result.data()+1, traces.data()+1, graphs);
  require(result.front() == 0xa5 && result.back() == 0xa5, "output guards");
  uint64_t expected_graph = graph_hash(s, ss, ns, &st);
  for (int g=0; g<512; ++g) require(graphs[g] == expected_graph, "each of 512 independently built graphs");

  regex_t independent;
  require(regcomp(&independent, posix_pattern ? posix_pattern : pattern, REG_EXTENDED) == 0, "POSIX independent regex compilation");
  for (int i=0; i<count; ++i) {
    char *line = text.data()+offsets[i];
    regmatch_t extent;
    int code = regexec(&independent, line, 1, &extent, 0);
    require(code == 0 || code == REG_NOMATCH, "POSIX independent acceptance evaluated");
    bool expected = code == 0 && extent.rm_so == 0 && (size_t)extent.rm_eo == strlen(line);
    require(result[i+1] == expected, "independent full-line acceptance");
    if (literal_source) {
      int matched;
      uint64_t expected_trace = check_trace(p, s, line, &matched);
      require(result[i+1] == matched, "all actual results vs literal CUDA source CPU");
      require(traces[i+1] == expected_trace, "full lane run ordered-state trace fingerprint");
    }
    ++lines_checked;
  }
  regfree(&independent);
  _simpleReBuilder(&builder);
}

// Independent finite-language algebra. No Thompson graph or production parser:
// evaluate concatenation as relation composition, | as union, and repetition
// as reflexive/transitive closure of reachable string positions.
struct Node { int op, a, b, c, d; };
static Node nodes[100];
static int used;
static const char *input;
static int node(int op, int a=-1, int b=-1, int c=0, int d=0) {
  require(used < 100, "math AST capacity");
  nodes[used] = {op,a,b,c,d}; return used++;
}
static int expression();
static int atom() {
  int n;
  if (*input == '(') { ++input; n = expression(); require(*input++ == ')', "math group"); }
  else if (*input == '.') { ++input; n = node('D'); }
  else if (*input == '[') {
    ++input; int lo = *input++; require(*input++ == '-', "math range dash");
    int hi = *input++; require(*input++ == ']', "math range end");
    n = node('L',-1,-1,lo,hi);
  } else { if (*input == '\\') ++input; int c = *input++; n = node('L',-1,-1,c,c); }
  while (*input == '*' || *input == '+' || *input == '?') { int op = *input++; n = node(op,n); }
  return n;
}
static int concatenation() {
  int n = atom();
  while (*input && *input != ')' && *input != '|') n = node('C',n,atom());
  return n;
}
static int expression() {
  int n = concatenation();
  while (*input == '|') { ++input; n = node('|',n,concatenation()); }
  return n;
}
static bool algebra(const char *pattern, const char *text) {
  used = 0; input = pattern; int root = expression(); require(!*input, "math parse end");
  int len = strlen(text); require(len <= 8, "finite math fixture length");
  unsigned char relation[100][9][9] = {};
  for (int n=0; n<used; ++n) {
    Node x = nodes[n];
    for (int i=0; i<=len; ++i) for (int j=i; j<=len; ++j) {
      if (x.op == 'L' || x.op == 'D') relation[n][i][j] = j == i+1 &&
          (x.op == 'D' || (text[i] >= x.c && text[i] <= x.d));
      else if (x.op == '|') relation[n][i][j] = relation[x.a][i][j] || relation[x.b][i][j];
      else if (x.op == 'C') {
        for (int k=i; k<=j; ++k) relation[n][i][j] |= relation[x.a][i][k] && relation[x.b][k][j];
      } else relation[n][i][j] = relation[x.a][i][j] || ((x.op != '+') && i == j);
    }
    if (x.op == '*' || x.op == '+')
      for (int k=0; k<=len; ++k) for (int i=0; i<=len; ++i) for (int j=0; j<=len; ++j)
        relation[n][i][j] |= relation[n][i][k] && relation[n][k][j];
  }
  return relation[root][0][len];
}

static void finite_math() {
  const char *pats[] = {"a", "a|b", "a*b+", "(ab|b)*", "a?b?", "a+b*", ".*a", "[a-b]+", "a\\?", "(a?)*", "(a*)*"};
  for (const char *pat : pats) {
    char *raw = strdup(pat); SimpleReBuilder builder;
    simplifyRe(&raw, &builder); free(raw);
    State states[100], terminal = {}; terminal.c = Match; terminal.id = 100;
    int count; State *start = build_nfa(builder.re, states, &count, &terminal);
    for (int len=0; len<=8; ++len) for (int bits=0; bits<(1<<len); ++bits) {
      char text[9]; for (int i=0; i<len; ++i) text[i] = 'a'+((bits>>i)&1); text[len] = 0;
      List a,b;
      require(bool(panypmatch(start,text,&a,&b)) == algebra(pat,text), "independent finite-language relation algebra");
    }
    _simpleReBuilder(&builder);
  }
  require(algebra("a*b+", "aaabbb") && !algebra("a*b+", "ba"), "known concatenation/repetition math");
  require(algebra("a?b?", "") && !algebra("a+b*", ""), "known empty-language acceptance");
}

int main() {
  finite_math();
  // Empty text, empty lines, missing final newline, multi-pass grid-stride tails.
  corpus_case("", "a*");
  corpus_case("\n\nR\nRR\nJ\n?\n.|+*\nlast", ".*");
  corpus_case("\n\nR\nRR\nJ\n?\n.|+*\nlast", "R*");
  corpus_case(std::string(100000,'R')+"\nJ\n", "R+");
  std::string boundary;
  for (int i=0; i<163843; ++i) boundary += (i%160 == 159 || i%81920 == 0) ? "R\n" : "J\n";
  corpus_case(boundary,"R|J");
  corpus_case("0\n5\n9\nQ\n", "\\d", true, "[0-9]");
  // Source \w expands to >100 states and overflows its device array. Validate
  // the expansion but explicitly reject execution at the original capacity.
  {
    char *raw = strdup("\\w"); SimpleReBuilder b;
    simplifyRe(&raw, &b); free(raw);
    char post[BUFFER_SIZE];
    require(SourceCPU::pre2post(b.re, post) != NULL && !valid_state_count(post),
            "source word extension exceeds original device capacity, safely rejected");
    _simpleReBuilder(&b);
  }
  corpus_case("A\nC\nD\n", "[A-C]");
  corpus_case(" \n\t\nX\n", "\\s", true, "( |\t|\n)");
  corpus_case("\n\ta\nx\n", "\\ta?", true, "\ta?");
  // Original GPU closure never terminates for these nullable epsilon cycles;
  // independently validate their mathematical language, not GPU equivalence.
  corpus_case("\na\naaaa\nb\n", "(a?)*", false);
  const char *files[] = {"testcases/20000_leagues.txt", "testcases/lua.lines.js.txt",
                        "testcases/passwd_perline_delboca.txt", "testcases/romeojuliet.txt"};
  for (const char *file : files) {
    std::string text = load(file);
    for (const char *pattern : patterns) corpus_case(text,pattern);
    printf("PASS full source CPU states/lines/results and independent acceptance: %s\n",file);
    fflush(stdout);
  }
  printf("PASS %llu checks, %llu lines, %llu character steps, %llu ordered active-state entries\n",
         checks,lines_checked,characters,state_entries);
}
