#ifndef GREP_SOURCE_CPU_H
#define GREP_SOURCE_CPU_H
// Literal original CUDA putil.cu + pnfa.cu bodies, device qualifiers removed.
// Diagnostic only. No calls to production matching or closure.
#include "pnfa.h"
namespace SourceCPU {


inline State* pstate(int , State *, State *, State *, int *);
inline Frag pfrag(State *, Ptrlist *);
inline Ptrlist* plist1(State **);
inline void ppatch(Ptrlist *, State *);
inline Ptrlist* pappend(Ptrlist *, Ptrlist *);
inline State* ppost2nfa(char *, State *, int *, State *);


/* Allocate and initialize State */
inline State* pstate(int c, State *out, State *out1, 
    State *lstate, int *pnstate)
{
  State *s = lstate + *pnstate; // assign a state

  s->id = *pnstate;
  (*pnstate)++;
  s->lastlist = 0;
  s->c = c;
  s->out = out;
  s->out1 = out1;

  // device pointer of itself
  // serves no real purpose other than to help transfer the NFA over
  s->dev = NULL;

  s->free = 0;
  return s;
}


/* Initialize frag struct. */
inline Frag
pfrag(State *start, Ptrlist *out)
{
  Frag n = { start, out };
  return n;
}

/* Create singleton list containing just outp. */
inline Ptrlist*
plist1(State **outp)
{
  Ptrlist *l;

  l = (Ptrlist*)outp;
  l->next = NULL;
  return l;
}

/* Patch the list of states at out to point to start. */
inline void
ppatch(Ptrlist *l, State *s)
{
  Ptrlist *next;

  for(; l; l=next){
    next = l->next;
    l->s = s;
  }
}

/* Join the two lists l1 and l2, returning the combination. */
inline Ptrlist*
pappend(Ptrlist *l1, Ptrlist *l2)
{
  Ptrlist *oldl1;

  oldl1 = l1;
  while(l1->next)
    l1 = l1->next;
  l1->next = l2;
  return oldl1;
}


/*
 * Convert postfix regular expression to NFA.
 * Return start state.
 */

inline State*
ppost2nfa(char *postfix, State *lstate, int *pnstate, State *pmatchstate)
{
  char *p;
  Frag stack[1000], *stackp, e1, e2, e;
  State *s;

  // fprintf(stderr, "postfix: %s\n", postfix);

  if(postfix == NULL)
    return NULL;

#define push(s) do { if (stackp >= stack + 1000) return NULL; *stackp++ = (s); } while (0)
#define pop()   (stackp <= stack ? (Frag){NULL, NULL} : *--stackp)

  stackp = stack;
  for(p=postfix; *p; p++){
    switch(*p){
      case ANY: /* any (.) */
        s = pstate(Any, NULL, NULL, lstate, pnstate);
        push(pfrag(s, plist1(&s->out)));
        break;
      default:
        s = pstate(*p, NULL, NULL, lstate, pnstate);
        push(pfrag(s, plist1(&s->out)));
        break;
      case CONCATENATE:  /* catenate */
        e2 = pop();
        e1 = pop();
        ppatch(e1.out, e2.start);
        push(pfrag(e1.start, e2.out));
        break;
      case ALTERNATE:  /* alternate (|)*/
        e2 = pop();
        e1 = pop();
        s = pstate(Split, e1.start, e2.start, lstate, pnstate);
        push(pfrag(s, pappend(e1.out, e2.out)));
        break;
      case QUESTION:  /* zero or one (?)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        push(pfrag(s, pappend(e.out, plist1(&s->out1))));
        break;
      case STAR:  /* zero or more (*)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        ppatch(e.out, s);
        push(pfrag(s, plist1(&s->out1)));
        break;
      case PLUS:  /* one or more (+)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        ppatch(e.out, s);
        push(pfrag(e.start, plist1(&s->out1)));
        break;
    }
  }

  e = pop();
  if(stackp != stack)
    return NULL;

  //ppatch(e.out, &pmatchstate);
  ppatch(e.out, pmatchstate);

  return e.start;
#undef pop
#undef push
}
 

inline void paddstate(List*, State*, List*);
inline void pstep(List*, int, List *);



inline int pstrlen(char *str) {
  int len = 0; 
  while(*str != 0) {
    len ++;
    str += 1;
  }
  return len;
}

/*
 * Convert infix regexp re to postfix notation.
 * Insert ESC (or 0x1b) as explicit concatenation operator.
 * Cheesy parser, return static buffer.
 */
inline char * pre2post(char *re, char *dst)
{
  int nalt, natom;
  struct {
    int nalt;
    int natom;
  } paren[100], *p;

  p = paren;
  nalt = 0;
  natom = 0;

  int len = pstrlen(re);
  if(len >= BUFFER_SIZE/2)
    return NULL;
  for(; *re; re++){
    switch(*re){
      case PAREN_OPEN: // (
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }
        if(p >= paren+100)
          return NULL;
        p->nalt = nalt;
        p->natom = natom;
        p++;
        nalt = 0;
        natom = 0;
        break;
      case ALTERNATE: // |
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        nalt++;
        break;
      case PAREN_CLOSE: // )
        if(p == paren)
          return NULL;
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        for(; nalt > 0; nalt--)
          *dst++ = ALTERNATE;
        --p;
        nalt = p->nalt;
        natom = p->natom;
        natom++;
        break;
      case STAR: // *
      case PLUS: // +
      case QUESTION: // ?
        if(natom == 0)
          return NULL;
        *dst++ = *re;
        break;
      default:
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }  
        *dst++ = *re;
        natom++;
        break;
    }
  }
  if(p != paren)
    return NULL;
  while(--natom > 0)
    *dst++ = CONCATENATE;
  for(; nalt > 0; nalt--)
    *dst++ = ALTERNATE;
  *dst = 0;

  return dst;
}



/* Compute initial state list */
  inline List*
pstartlist(State *start, List *l)
{
  l->n = 0;

  List addStartState;
  paddstate(l, start, &addStartState);
  return l;
}

/* Check whether state list contains a match. */
  inline int
ispmatch(List *l)
{
  int i;

  for(i=0; i<l->n; i++) {
    if(l->s[i]->c == Match)
      return 1;
  }
  return 0;
}

/* Add s to l, following unlabeled arrows. */
  inline void
paddstate(List *l, State *s, List *addStateList)
{  
  addStateList->n = 0;
  PUSH(addStateList, s);
  /* follow unlabeled arrows */
  while(!IS_EMPTY(addStateList)) {  

    s = POP(addStateList);

    // lastlist check is present to ensure that if
    // multiple states point to this state, then only
    //one instance of the state is added to the list
    if(s == NULL);
    else if (s->c == Split) {
      PUSH(addStateList, s->out);
      PUSH(addStateList, s->out1);  
    }
    else {
      l->s[l->n++] = s;
    }
  }
}

/*
 * pstep the NFA from the states in clist
 * past the character c,
 * to create next NFA state set nlist.
 */
  inline void
pstep(List *clist, int c, List *nlist)
{
  int i;
  State *s;
  nlist->n = 0;
  for(i=0; i<clist->n; i++){
    s = clist->s[i];

    if(s->c == c || s->c == Any){
      List addStartState;
      paddstate(nlist, s->out, &addStartState);
    }
  }
}

/* Run NFA to determine whether it matches s. */
  inline int
pmatch(State *start, char *s, List *dl1, List *dl2)
{
  int c;
  List *clist, *nlist, *t;

  clist = pstartlist(start, dl1);
  nlist = dl2;
  for(; *s; s++){
    c = *s & 0xFF;
    pstep(clist, c, nlist);
    t = clist; clist = nlist; nlist = t;  // swap clist, nlist 
  }
  return ispmatch(clist);
}

/* Check for a string match at all possible start positions */
inline int panypmatch(State *start, char *s, List *dl1, List *dl2) { 
  int c;
  List *clist, *nlist, *t;

  clist = pstartlist(start, dl1);
  nlist = dl2;
  for(; *s; s++){
    c = *s & 0xFF;
    pstep(clist, c, nlist);
    t = clist; clist = nlist; nlist = t;  // swap clist, nlist 
  }
  return ispmatch(clist);
}




}
#endif

