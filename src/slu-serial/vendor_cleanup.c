/* Original NICSLU2013 ChenXiaoming cleanup routines, single-thread branch only.
 * Numeric factorization/parallel creation/scheduling are NOT linked or used.
 * Derived from bundled LGPL sources; see data/nicslu/lesser.txt and LICENSE.
 */
#include "nicslu.h"
#include "nicslu_internal.h"
int NicsLU_DestroyThreads(SNicsLU* s) {
  if(!s)return NICSLU_ARGUMENT_ERROR;
  if(s->flag[3]&&s->cfgi[5]>1)abort(); /* impossible in this serial-only graph */
  s->flag[3]=FALSE;s->cfgi[5]=s->cfgi[7]=1;s->thread_work=NICSLU_WORK_NONE;
  free(s->thread_id);s->thread_id=NULL;
  free(s->thread_arg);s->thread_arg=NULL;
  free(s->thread_finish);s->thread_finish=NULL;
  free(s->cluster_start);s->cluster_start=NULL;s->cluster_end=NULL;
  if(s->workspace_mt1){free(s->workspace_mt1[0]);free(s->workspace_mt1);s->workspace_mt1=NULL;}
  if(s->workspace_mt2){free(s->workspace_mt2[0]);free(s->workspace_mt2);s->workspace_mt2=NULL;}
  s->thread_active=NULL;return NICS_OK;
}
int _I_NicsLU_DestroyScheduler(SNicsLU* s) {
  if(!s)return NICSLU_ARGUMENT_ERROR;
  free(s->wkld_est);s->wkld_est=NULL;s->len_est=NULL;
  free(s->row_state);s->row_state=NULL;
  free(s->aeg_data);s->aeg_data=NULL;
  s->aeg_header=s->aeg_refact_data=s->aeg_refact_header=NULL;
  if(s->lu_array2){for(uint__t i=0;i<s->n;++i)free(s->lu_array2[i]);free(s->lu_array2);s->lu_array2=NULL;}
  s->flag[4]=FALSE;return NICS_OK;
}
