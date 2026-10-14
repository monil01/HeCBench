/*
 * Inverts a square matrix (stored as a 1D float array)
 * 
 * actualsize - the dimension of the matrix
 *
 * written by Mike Dinolfo 12/98
 * version 1.0
 */
void invert_cpu(float* data, int actualsize, float* log_determinant)  {
  int maxsize = actualsize;
  int n = actualsize;
  *log_determinant = 0.0;

  if (actualsize == 1) { // special case, dimensionality == 1
    *log_determinant = logf(data[0]);
    data[0] = 1.0 / data[0];
  } else if(actualsize >= 2) { // dimensionality >= 2
    for (int i=1; i < actualsize; i++) data[i] /= data[0]; // normalize row 0
    for (int i=1; i < actualsize; i++)  { 
      for (int j=i; j < actualsize; j++)  { // do a column of L
        float sum = 0.0;
        for (int k = 0; k < i; k++)  
          sum += data[j*maxsize+k] * data[k*maxsize+i];
        data[j*maxsize+i] -= sum;
      }
      if (i == actualsize-1) continue;
      for (int j=i+1; j < actualsize; j++)  {  // do a row of U
        float sum = 0.0;
        for (int k = 0; k < i; k++)
          sum += data[i*maxsize+k]*data[k*maxsize+j];
        data[i*maxsize+j] = 
          (data[i*maxsize+j]-sum) / data[i*maxsize+i];
      }
    }

    for(int i=0; i<actualsize; i++) {
      *log_determinant += ::log10(fabs(data[i*n+i]));
      //printf("log_determinant: %e\n",*log_determinant); 
    }
    for ( int i = 0; i < actualsize; i++ )  // invert L
      for ( int j = i; j < actualsize; j++ )  {
        float x = 1.0;
        if ( i != j ) {
          x = 0.0;
          for ( int k = i; k < j; k++ ) 
            x -= data[j*maxsize+k]*data[k*maxsize+i];
        }
        data[j*maxsize+i] = x / data[j*maxsize+j];
      }
    for ( int i = 0; i < actualsize; i++ )   // invert U
      for ( int j = i; j < actualsize; j++ )  {
        if ( i == j ) continue;
        float sum = 0.0;
        for ( int k = i; k < j; k++ )
          sum += data[k*maxsize+j]*( (i==k) ? 1.0 : data[i*maxsize+k] );
        data[i*maxsize+j] = -sum;
      }
    for ( int i = 0; i < actualsize; i++ )   // final inversion
      for ( int j = 0; j < actualsize; j++ )  {
        float sum = 0.0;
        for ( int k = ((i>j)?i:j); k < actualsize; k++ )  
          sum += ((j==k)?1.0:data[j*maxsize+k])*data[k*maxsize+i];
        data[j*maxsize+i] = sum;
      }

  } else {
    PRINT("Error: Invalid dimensionality for invert(...)\n");
  }
}

///////////////////////////////////////////////////////////////////////////////
// Validate command line arguments
///////////////////////////////////////////////////////////////////////////////
static bool parse_count(const char* text,int* count) {
  char* end;
  errno=0;
  long value=strtol(text,&end,10);
  if (end==text || *end || errno || value<0 || value>INT_MAX) return false;
  *count=(int)value;
  return true;
}
int validateArguments(int argc, char** argv, int* num_clusters, int* target_num_clusters) {
  if(argc <= 5 && argc >= 4) {
    // parse num_clusters
    if(!parse_count(argv[1],num_clusters)) {
      printf("Invalid number of starting clusters\n\n");
      printUsage(argv);
      return 1;
    } 

    // Check bounds for num_clusters
    if(*num_clusters < 1) {
      printf("Invalid number of starting clusters\n\n");
      printUsage(argv);
      return 1;
    }

    // parse infile
    FILE* infile = fopen(argv[2],"r");
    if(!infile) {
      printf("Invalid infile.\n\n");
      printUsage(argv);
      return 2;
    } 

    fclose(infile);

    // parse target_num_clusters
    if(argc == 5) {
      if(!parse_count(argv[4],target_num_clusters)) {
        printf("Invalid number of desired clusters.\n\n");
        printUsage(argv);
        return 4;
      }
      if(*target_num_clusters < 0 || *target_num_clusters > *num_clusters) {
        printf("target_num_clusters must be less than equal to num_clusters\n\n");
        printUsage(argv);
        return 4;
      }
    } else {
      *target_num_clusters = 0;
    }

    return 0;
  } else {
    printUsage(argv);
    return 1;
  }
}

///////////////////////////////////////////////////////////////////////////////
// Print usage statement
///////////////////////////////////////////////////////////////////////////////
void printUsage(char** argv)
{
  printf("Usage: %s num_clusters infile outfile [target_num_clusters]\n",argv[0]);
  printf("\t num_clusters: The number of starting clusters\n");
  printf("\t infile: ASCII space-delimited FCS data file\n");
  printf("\t outfile: Clustering results output file\n");
  printf("\t target_num_clusters: A desired number of clusters. Must be less than or equal to num_clusters\n");
}

void writeCluster(FILE* f, clusters_t &clusters, const int c, const int num_dimensions) {
  fprintf(f,"Probability: %f\n", clusters.pi[c]);
  fprintf(f,"N: %f\n",clusters.N[c]);
  fprintf(f,"Means: ");
  for(int i=0; i<num_dimensions; i++){
    fprintf(f,"%f ",clusters.means[c*num_dimensions+i]);
  }
  fprintf(f,"\n");

  fprintf(f,"\nR Matrix:\n");
  for(int i=0; i<num_dimensions; i++) {
    for(int j=0; j<num_dimensions; j++) {
      fprintf(f,"%f ", clusters.R[c*num_dimensions*num_dimensions+i*num_dimensions+j]);
    }
    fprintf(f,"\n");
  }
  fflush(f);   
}


void add_clusters(clusters_t &clusters, const int c1, const int c2, clusters_t &temp_cluster, const int num_dimensions) {
  float wt1,wt2;

  wt1 = (clusters.N[c1]) / (clusters.N[c1] + clusters.N[c2]);
  wt2 = 1.0f - wt1;

  // Compute new weighted means
  for(int i=0; i<num_dimensions;i++) {
    temp_cluster.means[i] = wt1*clusters.means[c1*num_dimensions+i] + wt2*clusters.means[c2*num_dimensions+i];
  }

  // Compute new weighted covariance
  for(int i=0; i<num_dimensions; i++) {
    for(int j=i; j<num_dimensions; j++) {
      // Compute R contribution from cluster1
      temp_cluster.R[i*num_dimensions+j] = ((temp_cluster.means[i]-clusters.means[c1*num_dimensions+i])
          *(temp_cluster.means[j]-clusters.means[c1*num_dimensions+j])
          +clusters.R[c1*num_dimensions*num_dimensions+i*num_dimensions+j])*wt1;
      // Add R contribution from cluster2
      temp_cluster.R[i*num_dimensions+j] += ((temp_cluster.means[i]-clusters.means[c2*num_dimensions+i])
          *(temp_cluster.means[j]-clusters.means[c2*num_dimensions+j])
          +clusters.R[c2*num_dimensions*num_dimensions+i*num_dimensions+j])*wt2;
      // Because its symmetric...
      temp_cluster.R[j*num_dimensions+i] = temp_cluster.R[i*num_dimensions+j];
    }
  }

  // Compute pi
  temp_cluster.pi[0] = clusters.pi[c1] + clusters.pi[c2];

  // compute N
  temp_cluster.N[0] = clusters.N[c1] + clusters.N[c2];

  float log_determinant;
  // Copy R to Rinv matrix
  memcpy(temp_cluster.Rinv,temp_cluster.R,sizeof(float)*num_dimensions*num_dimensions);
  // Invert the matrix
  invert_cpu(temp_cluster.Rinv,num_dimensions,&log_determinant);
  // Compute the constant
  temp_cluster.constant[0] = (-num_dimensions)*0.5f*::logf(2.0f*PI)-0.5f*log_determinant;

  // avgvar same for all clusters
  temp_cluster.avgvar[0] = clusters.avgvar[0];
}

void copy_cluster(clusters_t &dest, const int c_dest, clusters_t &src, const int c_src, const int num_dimensions) {
  dest.N[c_dest] = src.N[c_src];
  dest.pi[c_dest] = src.pi[c_src];
  dest.constant[c_dest] = src.constant[c_src];
  dest.avgvar[c_dest] = src.avgvar[c_src];
  memcpy(&(dest.means[c_dest*num_dimensions]),&(src.means[c_src*num_dimensions]),sizeof(float)*num_dimensions);
  memcpy(&(dest.R[c_dest*num_dimensions*num_dimensions]),&(src.R[c_src*num_dimensions*num_dimensions]),sizeof(float)*num_dimensions*num_dimensions);
  memcpy(&(dest.Rinv[c_dest*num_dimensions*num_dimensions]),&(src.Rinv[c_src*num_dimensions*num_dimensions]),sizeof(float)*num_dimensions*num_dimensions);
  // do we need to copy memberships?
}

void printCluster(clusters_t &clusters, const int c, const int num_dimensions) {
  writeCluster(stdout,clusters,c,num_dimensions);
}

float cluster_distance(clusters_t &clusters, const int c1, const int c2, 
    clusters_t &temp_cluster, const int num_dimensions) {
  // Add the clusters together, this updates pi,means,R,N and stores in temp_cluster
  add_clusters(clusters,c1,c2,temp_cluster,num_dimensions);

  return clusters.N[c1]*clusters.constant[c1] + clusters.N[c2]*clusters.constant[c2] 
    - temp_cluster.N[0]*temp_cluster.constant[0];
}


// Free the cluster data structures on host
void freeCluster(clusters_t* c) {
  free(c->N);
  free(c->pi);
  free(c->constant);
  free(c->avgvar);
  free(c->means);
  free(c->R);
  free(c->Rinv);
  free(c->memberships);
}


// Setup the cluster data structures on host
void setupCluster(clusters_t* c, const int num_clusters, const int num_events, const int num_dimensions) {
  c->N = (float*) malloc(sizeof(float)*num_clusters);
  c->pi = (float*) malloc(sizeof(float)*num_clusters);
  c->constant = (float*) malloc(sizeof(float)*num_clusters);
  c->avgvar = (float*) malloc(sizeof(float)*num_clusters);
  c->means = (float*) malloc(sizeof(float)*num_dimensions*num_clusters);
  c->R = (float*) malloc(sizeof(float)*num_dimensions*num_dimensions*num_clusters);
  c->Rinv = (float*) malloc(sizeof(float)*num_dimensions*num_dimensions*num_clusters);
  //c->memberships = (float*) malloc(sizeof(float)*num_events*num_clusters);
  c->memberships = (float*) malloc(sizeof(float)*size_t(num_events)*num_clusters);
  if (!c->N || !c->pi || !c->constant || !c->avgvar || !c->means || !c->R || !c->Rinv || !c->memberships) {
    freeCluster(c);
    throw std::bad_alloc();
  }
}



clusters_t* cluster(int original_num_clusters,int desired_num_clusters,int* final_num_clusters,
                    int num_dimensions,int num_events,float* fcs_data_by_event) {
  const int D=num_dimensions, N=num_events;
  const int stop_number=desired_num_clusters==0 ? 1 : desired_num_clusters;
  int ideal_num_clusters=original_num_clusters;
  std::vector<float> dimension_data(size_t(D)*N);
  for (int e=0;e<N;++e) for (int d=0;d<D;++d)
    dimension_data[d*N+e]=fcs_data_by_event[e*D+d];
  PRINT("Number of events: %d\n",N);
  PRINT("Number of dimensions: %d\n\n",D);
  PRINT("Starting with %d cluster(s), will stop at %d cluster(s).\n",original_num_clusters,stop_number);
  clusters_t clusters, scratch;
  setupCluster(&clusters,original_num_clusters,N,D);
  clusters_t* saved=(clusters_t*)malloc(sizeof(clusters_t));
  if (!saved) { freeCluster(&clusters); throw std::bad_alloc(); }
  setupCluster(saved,original_num_clusters,N,D);
  setupCluster(&scratch,1,N,D);
  seed_source(fcs_data_by_event,clusters,D,original_num_clusters,N);
  constants_source(clusters,D,original_num_clusters);
  float epsilon=(1+D+0.5f*(D+1)*D)*logf((float)N*D)*0.001f;
  PRINT("Gaussian.cu: epsilon = %f\n",epsilon);
  float min_rissanen=FLT_MAX;
  unsigned long long updates=0, regroups=0, pairs=0;
  for (int K=original_num_clusters;K>=stop_number;--K) {
    float likelihood=estep_source(dimension_data.data(),clusters,D,K,N);
    ++regroups;
    float change=epsilon*2;
    int iters=0;
    PRINT("Performing EM algorithm on %d clusters.\n",K);
    while (iters<MIN_ITERS || (fabs(change)>epsilon && iters<MAX_ITERS)) {
      float old_likelihood=likelihood;
      mstep_source(dimension_data.data(),clusters,D,K,N);
      constants_source(clusters,D,K);
      likelihood=estep_source(dimension_data.data(),clusters,D,K,N);
      change=likelihood-old_likelihood;
      ++iters; ++updates; ++regroups;
    }
    float rissanen=-likelihood+0.5f*(K*(1.0f+D+0.5f*(D+1.0f)*D)-1.0f)*::logf((float)N*D);
    PRINT("\nLikelihood: %e\n",likelihood);
    PRINT("\nRissanen Score: %e\n",rissanen);
    if (K==original_num_clusters || (rissanen<min_rissanen && desired_num_clusters==0) || K==desired_num_clusters) {
      min_rissanen=rissanen;
      ideal_num_clusters=K;
      memcpy(saved->N,clusters.N,sizeof(float)*K);
      memcpy(saved->pi,clusters.pi,sizeof(float)*K);
      memcpy(saved->constant,clusters.constant,sizeof(float)*K);
      memcpy(saved->avgvar,clusters.avgvar,sizeof(float)*K);
      memcpy(saved->means,clusters.means,sizeof(float)*D*K);
      memcpy(saved->R,clusters.R,sizeof(float)*D*D*K);
      memcpy(saved->Rinv,clusters.Rinv,sizeof(float)*D*D*K);
      memcpy(saved->memberships,clusters.memberships,sizeof(float)*N*K);
    }
    if (K>stop_number) {
      for (int i=K-1;i>=0;--i) if (clusters.N[i]<0.5) {
        for (int j=i;j<K-1;++j) copy_cluster(clusters,j,clusters,j+1,D);
        --K;
      }
      // Source pair (0,1) is undefined with fewer than two survivors: fail
      // explicitly instead of inventing convergence or merging invalid memory.
      if (K<2) {
        fprintf(stderr,"Cannot reduce source model: fewer than two nonempty clusters\n");
        freeCluster(&scratch);freeCluster(&clusters);freeCluster(saved);free(saved);
        return NULL;
      }
      int min_c1=0,min_c2=1;
      float min_distance=0.f;
      for (int c1=0;c1<K;++c1) for (int c2=c1+1;c2<K;++c2) {
        float distance=cluster_distance(clusters,c1,c2,scratch,D);
        ++pairs;
        if ((c1==0 && c2==1) || distance<min_distance) {
          min_distance=distance; min_c1=c1; min_c2=c2;
        }
      }
      PRINT("\nMinimum distance between (%d,%d). Combining clusters\n",min_c1,min_c2);
      add_clusters(clusters,min_c1,min_c2,scratch,D);
      copy_cluster(clusters,min_c1,scratch,0,D);
      for (int i=min_c2;i<K-1;++i) copy_cluster(clusters,i,clusters,i+1,D);
    }
  }
  PRINT("\nFinal rissanen Score was: %f, with %d clusters.\n",min_rissanen,ideal_num_clusters);
  printf("Source stage counts: Msteps=%llu Esteps=%llu merge_pairs=%llu\n",updates,regroups,pairs);
  freeCluster(&scratch);
  freeCluster(&clusters);
  *final_num_clusters=ideal_num_clusters;
  return saved;
}
