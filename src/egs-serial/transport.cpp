// Source geometry and transport formulas from egs-cuda/kernels.cu.
// Determine the index i such that the point p lies between bounds[i] and bounds[i+1].
// Code was taken from the function isWhere of the class EGS_PlanesT in the file
// egs_planes.h (v 1.17 2009/07/06) and the function findRegion of the class EGS_BaseGeometry
// in the file egs_base_geometry.h (v 1.26 2008/09/22) of the EGSnrc C++ Class Library.
 int isWhere(float p, uint nreg, float *bounds) {
  if ((p < bounds[0]) || (p > bounds[nreg]))
    return -1;
  if (nreg == 1)
    return 0;

  int ml = 0;
  int mu = nreg;
  while (mu - ml > 1) {
    int mav = (ml + mu) / 2;
    if (p <= bounds[mav])
      mu = mav; 
    else 
      ml = mav;
  }
  return  mu - 1;
}

// Determine the distance t to the next voxel boundary for the particle p and return
// the region index that the particle will enter.
// Code was taken from the function howfar of the class EGS_XYZGeometry in the file
// egs_nd_geometry.h (v 1.26 2009/07/06) of the EGSnrc C++ Class Library.
// Our region indices are shifted by 1 because our outside region is 0, while
// the outside region in the EGSnrc C++ Class Library is -1.
 uint howfar(indices idx, particle_t &p, float &t) {
  if (p.region > 0) {
    // because of the above mentioned shift, we have to substract 1
    uint ir = p.region - 1;

    int iz = ir / (phantom.N.x * phantom.N.y); 
    ir -= iz * phantom.N.x * phantom.N.y; 
    int iy = ir / phantom.N.x;
    int ix = ir - iy * phantom.N.x;
    uint inew = p.region;

    if (p.u > 0.0F) {
      float d = (phantom.x_bounds[ix + 1] - p.x) / p.u;
      if (d <= t) { 
        t = d; 
        if (ix + 1 < phantom.N.x) 
          inew = p.region + 1; 
        else 
          inew = 0;
      }
    }
    else if (p.u < 0.0F) {
      float d = (phantom.x_bounds[ix] - p.x) / p.u;
      if (d <= t) { 
        t = d; 
        if (ix - 1 >= 0) 
          inew = p.region - 1; 
        else 
          inew = 0;
      }
    }

    if (p.v > 0.0F) {
      float d = (phantom.y_bounds[iy + 1] - p.y) / p.v;
      if (d <= t) { 
        t = d; 
        if (iy + 1 < phantom.N.y) 
          inew = p.region + phantom.N.x; 
        else 
          inew = 0;
      }
    }
    else if (p.v < 0.0F) {
      float d = (phantom.y_bounds[iy] - p.y) / p.v;
      if (d <= t) { 
        t = d; 
        if (iy - 1 >= 0) 
          inew = p.region - phantom.N.x; 
        else 
          inew = 0;
      }
    }

    if (p.w > 0.0F) {
      float d = (phantom.z_bounds[iz + 1] - p.z) / p.w;
      if (d <= t) { 
        t = d; 
        if (iz + 1 < phantom.N.z) 
          inew = p.region + phantom.N.x * phantom.N.y; 
        else 
          inew = 0;
      }
    }
    else if (p.w < 0.0F) {
      float d = (phantom.z_bounds[iz] - p.z) / p.w;
      if (d <= t) { 
        t = d; 
        if (iz - 1 >= 0) 
          inew = p.region - phantom.N.x * phantom.N.y; 
        else 
          inew = 0;
      }
    }

    return inew;
  }
  // this part corresponds to the function howfarFromOut of the class EGS_XYZGeometry 
  // in the file egs_nd_geometry.h (v 1.26 2009/07/06) of the EGSnrc C++ Class Library
  else {
    int ix, iy, iz;
    float t1;

    ix = -1;
    if ((p.x <= phantom.x_bounds[0]) && (p.u > 0.0F)) {
      t1 = (phantom.x_bounds[0] - p.x) / p.u; 
      ix = 0;
    }
    else if ((p.x >= phantom.x_bounds[phantom.N.x]) && (p.u < 0.0F)) {
      t1 = (phantom.x_bounds[phantom.N.x] - p.x) / p.u; 
      ix = phantom.N.x - 1;
    }

    if ((ix >= 0) && (t1 <= t)) {
      float y1 = p.y + p.v * t1;
      iy = isWhere(y1, phantom.N.y, phantom.y_bounds);

      if (iy >= 0) {
        float z1 = p.z + p.w * t1;
        iz = isWhere(z1, phantom.N.z, phantom.z_bounds);

        if (iz >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1;             
        }
      }
    }

    iy = -1;
    if ((p.y <= phantom.y_bounds[0]) && (p.v > 0.0F)) {
      t1 = (phantom.y_bounds[0] - p.y) / p.v; 
      iy = 0;
    }
    else if ((p.y >= phantom.y_bounds[phantom.N.y]) && (p.v < 0.0F)) {
      t1 = (phantom.y_bounds[phantom.N.y] - p.y) / p.v; 
      iy = phantom.N.y - 1;
    }

    if ((iy >= 0) && (t1 <= t)) {
      float x1 = p.x + p.u * t1;
      ix = isWhere(x1, phantom.N.x, phantom.x_bounds);

      if (ix >= 0) {
        float z1 = p.z + p.w * t1;
        iz = isWhere(z1, phantom.N.z, phantom.z_bounds);

        if (iz >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1; 
        }
      }
    }

    iz = -1;
    if ((p.z <= phantom.z_bounds[0]) && (p.w > 0.0F)) {
      t1 = (phantom.z_bounds[0] - p.z) / p.w; 
      iz = 0;
    }
    else if ((p.z >= phantom.z_bounds[phantom.N.z]) && (p.w < 0.0F)) {
      t1 = (phantom.z_bounds[phantom.N.z] - p.z) / p.w; 
      iz = phantom.N.z - 1;
    }

    if ((iz >= 0) && (t1 <= t)) {
      float x1 = p.x + p.u * t1;
      ix = isWhere(x1, phantom.N.x, phantom.x_bounds);

      if (ix >= 0) {
        float y1 = p.y + p.v * t1;
        iy = isWhere(y1, phantom.N.y, phantom.y_bounds);

        if (iy >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1; 
        }
      }
    }

    return 0;
  }
}

/**********************************************************************
 * THIS FUNCTION MUST *ALWAYS* BE CALLED BY *ALL* THREADS IN THE WARP *
 **********************************************************************/
// This is the subroutine UPHI(IENTRY,LVL) with IENTRY = 2 and LVL = 1 in the file 
// egsnrc.mortran (v 1.72 2011/05/05) of the EGSnrc code system.
// However, note that we are not using the box method implemented in the macro 
// $SELECT-AZIMUTHAL-ANGLE, because that involves a sampling loop and then all
// threads would have to wait until the last thread has finished the loop. Calculating
// sin and cos with __sincosf is not that expensive, so we use that instead.
// Note that this is based on assumption and was not experimentally verified.
 void uphi21(indices idx, float costhe, float sinthe, particle_t &p) {
  float r1 = get_rand(idx);

  if (p.process) {
    float phi = 2.0F * 3.14159265F * r1;
    float cosphi, sinphi;
    sinphi = sinf(phi); cosphi = cosf(phi);

    float sinps2 = p.u * p.u + p.v * p.v;
    // small polar angle
    if (sinps2 < SMALL_POLAR_ANGLE_THRESHOLD) {
      p.u = sinthe * cosphi;
      p.v = sinthe * sinphi;
      p.w = p.w * costhe;
    }
    else {
      float sinpsi = sqrt(sinps2);
      float us = sinthe * cosphi;
      float vs = sinthe * sinphi;
      float sindel = p.v / sinpsi;
      float cosdel = p.u / sinpsi;

      p.u = p.w * cosdel * us - sindel * vs + p.u * costhe; 
      p.v = p.w * sindel * us + cosdel * vs + p.v * costhe;
      p.w = -sinpsi * us + p.w * costhe;
    }
  }
}

// Add the weight wt and energy e to the pixel (x,y) in the category cat. atomicAdd is
// used to avoid data hazards if multiple threads try to update the same pixel at the 
// same time.
 void score_pixel(indices idx, int x, int y, uchar cat, float wt, float e) {
  // score the particle if the pixel is on the detector
  if ((x >= 0) && (x < (int)detector.N.x) &&
      (y >= 0) && (y < (int)detector.N.y)) {
    detector_scores_count[idx.b][cat][y * detector.N.x + x] += wt;
    detector_scores_energy[idx.b][cat][y * detector.N.x + x] += e;
  }
}


/* * * * * * * * * * * * * * *
 * Simulation Step Functions *
 * * * * * * * * * * * * * * */

// Create a new particle.
// This is essentially the function getNextParticle of the class EGS_CollimatedSource in the
// EGSnrc C++ Class Library with a source shape EGS_PointShape, target shape EGS_RectangleShape
// and a spectrum EGS_MonoEnergy or EGS_TabulatedSpectrum (the underlying EGS_AliasTable has 
// type = 1, i.e. it is a histogram).
 void new_particle(indices idx, particle_t &p, volatile float *weight_list) {
  float r1 = get_rand(idx);
  float r2 = get_rand(idx);

  // for spectrum
#ifdef USE_ENERGY_SPECTRUM
  float r3 = get_rand(idx);
  float r4 = get_rand(idx); 
#endif

  if (p.process) {
    // set charge and next step
    p.charge = 0;
    p.reserved = 0;
    p.status = p_photon_step;

    // set energy and region
    p.region = 0;

#ifdef USE_ENERGY_SPECTRUM
    float aj = r3 * (float)source.n; 
    int j = (int)aj; 
    aj -= j;
    if (aj > source.wi[j])
      j = source.bin[j];

    float x = source.xi[j]; 
    float dx = source.xi[j+1] - x;

    p.e = x + dx * r4;
#else
    p.e = source.energy;
#endif

    // set source point
    p.x = source.source_point.x;
    p.y = source.source_point.y;
    p.z = source.source_point.z;

    // target point is uniformly distributed on rectangle
    float3 target_point = make_float3(source.rectangle_min.x + source.rectangle_size.x * r1, 
        source.rectangle_min.y + source.rectangle_size.y * r2, 
        source.rectangle_z);

    // calculate direction
    p.u = target_point.x - p.x;
    p.v = target_point.y - p.y;
    p.w = target_point.z - p.z;

    // normalize direction
    float d2i = 1 / (p.u * p.u + p.v * p.v + p.w * p.w);
    float di = sqrtf(d2i);
    p.u *= di;
    p.v *= di;
    p.w *= di;

    // calculate weight and set latch
    p.wt = source.rectangle_area * fabsf(p.w) * d2i;
    weight_list[idx.t] = p.wt;
    p.latch = 0;
  }    
  else
    weight_list[idx.t] = 0.0F;
}

// Photon energy fell below the cutoff energy, destroy the photon.
 void cutoff_discard(indices idx, particle_t &p) {
  if (p.process)
    p.status = p_empty;
}

// Propagate the photon to the detector.
 void user_discard(indices idx, particle_t &p) {
  if (!p.process)
    return;

  p.status = p_empty;

  // do not score if...
  if ((p.charge != 0) ||   // it is not a photon
      (p.region != 0) ||   // it is not in region 0 (outside)
      (p.w == 0.0F)) {     // it is not going parallel to the z direction
    return;
  }

  // propagate to image plane
  float delta = (detector.center.z - p.z) / p.w;

  // photon does not hit the detector
  if (delta < 0.0F)
    return;

  float2 pos = make_float2(p.x + delta * p.u,
      p.y + delta * p.v);

  // find pixel where the photon hits the detector
  float2 pix = make_float2((pos.x - detector.center.x) / detector.d.x + (float)detector.N.x / 2.0F,
      (pos.y - detector.center.y) / detector.d.y + (float)detector.N.y / 2.0F);

  float2 lower = make_float2(floorf(pix.x), floorf(pix.y));
  float2 upper = make_float2(ceilf(pix.x), ceilf(pix.y));

  int split = 0;
  int2 pixel;

  // split pixels if photon hits detector very close to pixel boundaries
  if (almostEqual(pix.x, lower.x)) {
    split += 1;
    pixel.x = (int)lower.x;
  } else if (almostEqual(pix.x, upper.x)) {
    split += 1;
    pixel.x = (int)upper.x;
  }
  else
    pixel.x = (int)lower.x;

  if (almostEqual(pix.y, lower.y)) {
    split += 2;
    pixel.y = (int)lower.y;
  } else if (almostEqual(pix.y, upper.y)) {
    split += 2;
    pixel.y = (int)upper.y;
  }
  else
    pixel.y = (int)lower.y;

  ushort num_compton = p.latch & 0xFFFFU;
  ushort num_rayleigh = p.latch >> 16;
  uchar cat = 0;

  if ((num_compton == 0) && (num_rayleigh == 0))
    cat = 0;
  else if ((num_compton == 1) && (num_rayleigh == 0))
    cat = 1;
  else if ((num_compton == 0) && (num_rayleigh == 1))
    cat = 2;
  else
    cat = 3;

  switch (split) {
    case 0:
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e * p.wt);
      break;

    case 1:
      p.wt /= 2.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y, cat, p.wt, p.e);
      break;

    case 2:
      p.wt /= 2.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x, pixel.y - 1, cat, p.wt, p.e);
      break;

    case 3:
      p.wt /= 4.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x, pixel.y - 1, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y - 1, cat, p.wt, p.e);
      break;
  }
}

// Transport the photon one step through the phantom and determine which (if any) interaction
// takes place next.
// This is the subroutine PHOTON in the file egsnrc.mortran (v 1.72 2011/05/05) of the EGSnrc 
// code system.
 void photon_step(indices idx, particle_t &p) {
  region_data_t reg_dat = region_data[p.region];

  if (p.process) {
    if (p.e <= reg_dat.pcut)
      p.status = p_cutoff_discard;
    else if (p.wt <= 0.0F)
      p.status = p_user_discard;       
  }

  float r1 = get_rand(idx);
  float dpmfp = -logf(r1);

  float gle = logf(p.e);
  int lgle = 0;
  float gmfpr0 = 0.0F;
  float tstep = 0.0F;
  float gmfp_val = 0.0F;
  float cohfac = 0.0F;
  ushort old_medium = reg_dat.med;

  if (p.process && (p.status == p_photon_step)) {
    if (reg_dat.med == VACUUM)
      tstep = VACUUM_STEP;
    else {
      float2 ge_dat = ge[reg_dat.med];
      lgle = (int)(ge_dat.x + ge_dat.y * gle);
      float2 gmfp_dat = gmfp[reg_dat.med * MXGE + lgle];
      gmfpr0 = gmfp_dat.x + gmfp_dat.y * gle;

      gmfp_val = gmfpr0 / reg_dat.rhof;

      if ((reg_dat.flags & f_rayleigh) > 0) {
        float2 cohe_dat = cohe[reg_dat.med * MXGE + lgle];
        cohfac = cohe_dat.x + cohe_dat.y * gle; 
        gmfp_val *= cohfac;
      }
      tstep = gmfp_val * dpmfp;
    }

    // HOWFAR
    uint new_region = howfar(idx, p, tstep);

    char idisc = 0;
    if (new_region == 0) {
      if (reg_dat.med == VACUUM)
        idisc = 1;
      else
        idisc = -1;
    }

    if (idisc > 0) {
      p.region = 0;
      p.status = p_user_discard;
    }
    else {
      p.x += p.u * tstep;
      p.y += p.v * tstep;
      p.z += p.w * tstep;

      if (reg_dat.med != VACUUM) 
        dpmfp = fmax(0.0F, dpmfp - tstep / gmfp_val);

      old_medium = reg_dat.med;

      if (new_region != p.region) {
        p.region = new_region;
        reg_dat = region_data[new_region];
      }

      if (p.e <= reg_dat.pcut)
        p.status = p_cutoff_discard;
      else if (idisc < 0)
        p.status = p_user_discard;
    } 
  }

  // determine next step if not already discarded 

  bool process = p.process && (p.status == p_photon_step);

  if (process && ((reg_dat.med != old_medium) || (reg_dat.med == VACUUM) || (dpmfp >= EPSGMFP))) {
    p.status = p_photon_step;
    process = false;
  }

  float r2 = get_rand(idx);
  if (process && ((reg_dat.flags & f_rayleigh) > 0)) {
    if (r2 < 1.0F - cohfac) {
      p.status = p_rayleigh;
      process = false;
    }
  }

  float r3 = get_rand(idx);
  if (process) {
    float2 gbr1_dat = gbr1[reg_dat.med * MXGE + lgle];
    float gbr1_val = gbr1_dat.x + gbr1_dat.y * gle;
    float2 gbr2_dat = gbr2[reg_dat.med * MXGE + lgle];
    float gbr2_val = gbr2_dat.x + gbr2_dat.y * gle;

    if ((r3 <= gbr1_val) && (p.e > 2.0F * ELECTRON_REST_MASS_FLOAT))
      p.status = p_pair;
    else {
      if (r3 < gbr2_val)
        p.status = p_compton; 
      else
        p.status = p_photo;
    }
  }
}

