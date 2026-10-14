#ifndef MCMD_SERIAL_STATE_IO_H
#define MCMD_SERIAL_STATE_IO_H
// Forensic output only, after original total-wall-time measurement.
static void mcmd_values(FILE *f, const double *v, int n) {
  for (int i=0; i<n; ++i) fprintf(f, "%a\n", v[i]);
}
static void mcmd_state(FILE *f, const System &s) {
  fprintf(f, "MCMD-state-v1 %zu %d %d\n", s.molecules.size(),
          s.constants.total_atoms, s.stats.MDstep);
  const double c[] = {s.stats.MDtime,s.constants.lagrange_multiplier,
    s.constants.NH_Q,s.constants.DOF,s.constants.ewald_alpha,
    s.pbc.volume,s.pbc.cutoff,s.stats.rd.value,s.stats.es.value,
    s.stats.potential.value,s.stats.kinetic.value,s.stats.temperature.value,
    s.stats.pressure.value,s.stats.totalE.value};
  mcmd_values(f,c,14);
  for (const Molecule &m: s.molecules) {
    fprintf(f,"M %d %d %zu %s\n",m.PDBID,int(m.frozen),m.atoms.size(),m.name.c_str());
    const double p[] = {m.mass,m.inertia}; mcmd_values(f,p,2);
    mcmd_values(f,m.com,3); mcmd_values(f,m.force,3);
    mcmd_values(f,m.vel,3); mcmd_values(f,m.ov,3);
    mcmd_values(f,m.torque,3); mcmd_values(f,m.ang_pos,3);
    mcmd_values(f,m.ang_vel,3); mcmd_values(f,m.ang_acc,3);
    mcmd_values(f,m.old_ang_acc,3); mcmd_values(f,m.diffusion_corr,3);
    for (const Atom &a: m.atoms) {
      fprintf(f,"A %d %d %s\n",a.PDBID,int(a.frozen),a.name.c_str());
      const double p[] = {a.mass,a.eps,a.sig,a.C,a.polar,a.V}; mcmd_values(f,p,6);
      mcmd_values(f,a.pos,3); mcmd_values(f,a.force,3);
      mcmd_values(f,a.vel,3); mcmd_values(f,a.ov,3);
      mcmd_values(f,a.torque,3); mcmd_values(f,a.dip,3);
    }
  }
}
static int mcmd_write_state(const System &s) {
  const char *path = getenv("MCMD_STATE_FILE");
  if (!path) return 0;
  FILE *f=fopen(path,"w");
  if (!f) { perror(path); return 2; }
  mcmd_state(f,s);
  int bad=ferror(f); if (fclose(f)) bad=1;
  return bad ? 2 : 0;
}
// Production has no per-step tracing or oracle invocation.
#ifdef MCMD_DIAGNOSTIC_TRACE
static void mcmd_trace(const System &s) {
  const char *path=getenv("MCMD_TRACE_FILE"); if (!path) return;
  FILE *f=fopen(path,"a"); if (!f) { perror(path); exit(2); }
  mcmd_state(f,s); if (fclose(f)) exit(2);
}
#define MCMD_TRACE(s) mcmd_trace(s)
#else
#define MCMD_TRACE(s) ((void)0)
#endif
#endif
