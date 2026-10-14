// Plain serial execution of original OMP work phases, all logical lanes.
struct HeartwallLane {
	int rot_row;
	int rot_col;
	int in2_rowlow;
	int in2_collow;
	int ic;
	int jc;
	int jp1;
	int ja1, ja2;
	int ip1;
	int ia1, ia2;
	int ja, jb;
	int ia, ib;
	fp s;
	int i;
	int j;
	int row;
	int col;
	int ori_row;
	int ori_col;
	int position;
	fp sum;
	int pos_ori;
	fp temp;
	fp temp2;
	int location;
	int cent;
	int tMask_row; 
	int tMask_col;
	fp largest_value_current = 0;
	fp largest_value = 0;
	int largest_coordinate_current = 0;
	int largest_coordinate = 0;
	fp fin_max_val = 0;
	int fin_max_coo = 0;
	int largest_row;
	int largest_col;
	int offset_row;
	int offset_col;
	fp mean;
	fp mean_sqr;
	fp variance;
	fp deviation;
	int pointer;
	int ori_pointer;
	int loc_pointer;
int ei_new;
};
HeartwallLane lane[NUMBER_THREADS] = {};
	int d_unique_point_no = bx < common.endoPoints ? bx : bx-common.endoPoints;
	int* d_unique_d_Row = bx < common.endoPoints ? endoRow: epiRow;
	int* d_unique_d_Col = bx < common.endoPoints ? endoCol: epiCol;
	int* d_unique_d_tRowLoc = bx < common.endoPoints ? tEndoRowLoc: tEpiRowLoc;
	int* d_unique_d_tColLoc = bx < common.endoPoints ? tEndoColLoc: tEpiColLoc;
	fp* d_in = bx < common.endoPoints ? &endoT[d_unique_point_no * common.in_elem] :
                                            &epiT[d_unique_point_no * common.in_elem] ;
	fp* d_unique_d_in2 = &in2[bx*common.in2_elem];
	fp* d_unique_d_conv = &conv[bx*common.conv_elem];
	fp* d_unique_d_in2_pad_cumv = &in2_pad_cumv[bx*common.in2_pad_cumv_elem];
	fp* d_unique_d_in2_pad_cumv_sel = &in2_pad_cumv_sel[bx*common.in2_pad_cumv_sel_elem];
	fp* d_unique_d_in2_sub_cumh = &in2_sub_cumh[bx*common.in2_sub_cumh_elem];
	fp* d_unique_d_in2_sub_cumh_sel = &in2_sub_cumh_sel[bx*common.in2_sub_cumh_sel_elem];
	fp* d_unique_d_in2_sub2 = &in2_sub2[bx*common.in2_sub2_elem];
	fp* d_unique_d_in2_sqr = &in2_sqr[bx*common.in2_sqr_elem];
	fp* d_unique_d_in2_sqr_sub2 = &in2_sqr_sub2[bx*common.in2_sqr_sub2_elem];
	fp* d_unique_d_in_sqr = &in_sqr[bx*common.in_sqr_elem];
	fp* d_unique_d_tMask = &tMask[bx*common.tMask_elem];
	fp* d_unique_d_mask_conv = &mask_conv[bx*common.mask_conv_elem];
	fp* d_in_mod_temp = &in_mod_temp[bx*common.in_elem];
	fp* d_in_partial_sum = &in_partial_sum[bx*common.in_cols];
	fp* d_in_sqr_partial_sum = &in_sqr_partial_sum[bx*common.in_sqr_rows];
	fp* d_par_max_val = &par_max_val[bx*common.mask_conv_rows];
	fp* d_par_max_coo = &par_max_coo[bx*common.mask_conv_rows];
	fp* d_in_final_sum = &in_final_sum[bx];
	fp* d_in_sqr_final_sum = &in_sqr_final_sum[bx];
	fp* d_denomT = &denomT[bx];
if (frame_no == 0) {
  // Source barrier phase 0: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		if(lane[tx].ei_new == 0){
			lane[tx].pointer = d_unique_point_no*common.no_frames+frame_no;
			d_unique_d_tRowLoc[lane[tx].pointer] = d_unique_d_Row[d_unique_point_no];
			d_unique_d_tColLoc[lane[tx].pointer] = d_unique_d_Col[d_unique_point_no];
		}
		lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in_rows == 0){
				lane[tx].row = common.in_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = d_unique_d_Row[d_unique_point_no] - 25 + lane[tx].row - 1;
			lane[tx].ori_col = d_unique_d_Col[d_unique_point_no] - 25 + lane[tx].col - 1;
			lane[tx].ori_pointer = lane[tx].ori_col*common.frame_rows+lane[tx].ori_row;
			d_in[lane[tx].col*common.in_rows+lane[tx].row] = frame[lane[tx].ori_pointer];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(0);
#endif
}
if (frame_no != 0) {
  // Source barrier phase 1: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].in2_rowlow = d_unique_d_Row[d_unique_point_no] - common.sSize;													
		lane[tx].in2_collow = d_unique_d_Col[d_unique_point_no] - common.sSize;
		lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_rows == 0){
				lane[tx].row = common.in2_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + lane[tx].in2_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + lane[tx].in2_collow - 1;
			d_unique_d_in2[lane[tx].ei_new] = frame[lane[tx].ori_col*common.frame_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(1);
#endif
  // Source barrier phase 2: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in_rows == 0){
				lane[tx].row = common.in_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].rot_row = (common.in_rows-1) - lane[tx].row;
			lane[tx].rot_col = (common.in_rows-1) - lane[tx].col;
			d_in_mod_temp[lane[tx].ei_new] = d_in[lane[tx].rot_col*common.in_rows+lane[tx].rot_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(2);
#endif
  // Source barrier phase 3: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.conv_elem){
			lane[tx].ic = (lane[tx].ei_new+1) % common.conv_rows;												
			lane[tx].jc = (lane[tx].ei_new+1) / common.conv_rows + 1;											
			if((lane[tx].ei_new+1) % common.conv_rows == 0){
				lane[tx].ic = common.conv_rows;
				lane[tx].jc = lane[tx].jc-1;
			}
			lane[tx].j = lane[tx].jc + common.joffset;
			lane[tx].jp1 = lane[tx].j + 1;
			if(common.in2_cols < lane[tx].jp1){
				lane[tx].ja1 = lane[tx].jp1 - common.in2_cols;
			}
			else{
				lane[tx].ja1 = 1;
			}
			if(common.in_cols < lane[tx].j){
				lane[tx].ja2 = common.in_cols;
			}
			else{
				lane[tx].ja2 = lane[tx].j;
			}
			lane[tx].i = lane[tx].ic + common.ioffset;
			lane[tx].ip1 = lane[tx].i + 1;
			if(common.in2_rows < lane[tx].ip1){
				lane[tx].ia1 = lane[tx].ip1 - common.in2_rows;
			}
			else{
				lane[tx].ia1 = 1;
			}
			if(common.in_rows < lane[tx].i){
				lane[tx].ia2 = common.in_rows;
			}
			else{
				lane[tx].ia2 = lane[tx].i;
			}
			lane[tx].s = 0;
			for(lane[tx].ja=lane[tx].ja1; lane[tx].ja<=lane[tx].ja2; lane[tx].ja++){
				lane[tx].jb = lane[tx].jp1 - lane[tx].ja;
				for(lane[tx].ia=lane[tx].ia1; lane[tx].ia<=lane[tx].ia2; lane[tx].ia++){
					lane[tx].ib = lane[tx].ip1 - lane[tx].ia;
					lane[tx].s = lane[tx].s + d_in_mod_temp[common.in_rows*(lane[tx].ja-1)+lane[tx].ia-1] * d_unique_d_in2[common.in2_rows*(lane[tx].jb-1)+lane[tx].ib-1];
				}
			}
			d_unique_d_conv[lane[tx].ei_new] = lane[tx].s;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(3);
#endif
  // Source barrier phase 4: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_pad_cumv_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_pad_cumv_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_pad_cumv_rows == 0){
				lane[tx].row = common.in2_pad_cumv_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			if(	lane[tx].row > (common.in2_pad_add_rows-1) &&														
				lane[tx].row < (common.in2_pad_add_rows+common.in2_rows) && 
				lane[tx].col > (common.in2_pad_add_cols-1) && 
				lane[tx].col < (common.in2_pad_add_cols+common.in2_cols)){
				lane[tx].ori_row = lane[tx].row - common.in2_pad_add_rows;
				lane[tx].ori_col = lane[tx].col - common.in2_pad_add_cols;
				d_unique_d_in2_pad_cumv[lane[tx].ei_new] = d_unique_d_in2[lane[tx].ori_col*common.in2_rows+lane[tx].ori_row];
			}
			else{																			
				d_unique_d_in2_pad_cumv[lane[tx].ei_new] = 0;
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(4);
#endif
  // Source barrier phase 5: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_cols){
			lane[tx].pos_ori = lane[tx].ei_new*common.in2_pad_cumv_rows;
			lane[tx].sum = 0;
			for(lane[tx].position = lane[tx].pos_ori; lane[tx].position < lane[tx].pos_ori+common.in2_pad_cumv_rows; lane[tx].position = lane[tx].position + 1){
				d_unique_d_in2_pad_cumv[lane[tx].position] = d_unique_d_in2_pad_cumv[lane[tx].position] + lane[tx].sum;
				lane[tx].sum = d_unique_d_in2_pad_cumv[lane[tx].position];
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(5);
#endif
  // Source barrier phase 6: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_sel_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_pad_cumv_sel_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_pad_cumv_sel_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_pad_cumv_sel_rows == 0){
				lane[tx].row = common.in2_pad_cumv_sel_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_pad_cumv_sel_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_pad_cumv_sel_collow - 1;
			d_unique_d_in2_pad_cumv_sel[lane[tx].ei_new] = d_unique_d_in2_pad_cumv[lane[tx].ori_col*common.in2_pad_cumv_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(6);
#endif
  // Source barrier phase 7: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub_cumh_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub_cumh_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub_cumh_rows == 0){
				lane[tx].row = common.in2_sub_cumh_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_pad_cumv_sel2_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_pad_cumv_sel2_collow - 1;
			d_unique_d_in2_sub_cumh[lane[tx].ei_new] = d_unique_d_in2_pad_cumv[lane[tx].ori_col*common.in2_pad_cumv_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(7);
#endif
  // Source barrier phase 8: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_elem){
			d_unique_d_in2_sub_cumh[lane[tx].ei_new] = d_unique_d_in2_pad_cumv_sel[lane[tx].ei_new] - d_unique_d_in2_sub_cumh[lane[tx].ei_new];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(8);
#endif
  // Source barrier phase 9: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_rows){
			lane[tx].pos_ori = lane[tx].ei_new;
			lane[tx].sum = 0;
			for(lane[tx].position = lane[tx].pos_ori; lane[tx].position < lane[tx].pos_ori+common.in2_sub_cumh_elem; lane[tx].position = lane[tx].position + common.in2_sub_cumh_rows){
				d_unique_d_in2_sub_cumh[lane[tx].position] = d_unique_d_in2_sub_cumh[lane[tx].position] + lane[tx].sum;
				lane[tx].sum = d_unique_d_in2_sub_cumh[lane[tx].position];
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(9);
#endif
  // Source barrier phase 10: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_sel_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub_cumh_sel_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub_cumh_sel_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub_cumh_sel_rows == 0){
				lane[tx].row = common.in2_sub_cumh_sel_rows - 1;
				lane[tx].col = lane[tx].col - 1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_sub_cumh_sel_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_sub_cumh_sel_collow - 1;
			d_unique_d_in2_sub_cumh_sel[lane[tx].ei_new] = d_unique_d_in2_sub_cumh[lane[tx].ori_col*common.in2_sub_cumh_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(10);
#endif
  // Source barrier phase 11: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub2_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub2_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub2_rows == 0){
				lane[tx].row = common.in2_sub2_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_sub_cumh_sel2_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_sub_cumh_sel2_collow - 1;
			d_unique_d_in2_sub2[lane[tx].ei_new] = d_unique_d_in2_sub_cumh[lane[tx].ori_col*common.in2_sub_cumh_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(11);
#endif
  // Source barrier phase 12: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			d_unique_d_in2_sub2[lane[tx].ei_new] = d_unique_d_in2_sub_cumh_sel[lane[tx].ei_new] - d_unique_d_in2_sub2[lane[tx].ei_new];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(12);
#endif
  // Source barrier phase 13: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sqr_elem){
			lane[tx].temp = d_unique_d_in2[lane[tx].ei_new];
			d_unique_d_in2_sqr[lane[tx].ei_new] = lane[tx].temp * lane[tx].temp;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(13);
#endif
  // Source barrier phase 14: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_pad_cumv_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_pad_cumv_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_pad_cumv_rows == 0){
				lane[tx].row = common.in2_pad_cumv_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			if(	lane[tx].row > (common.in2_pad_add_rows-1) &&													
				lane[tx].row < (common.in2_pad_add_rows+common.in2_sqr_rows) && 
				lane[tx].col > (common.in2_pad_add_cols-1) && 
				lane[tx].col < (common.in2_pad_add_cols+common.in2_sqr_cols)){
				lane[tx].ori_row = lane[tx].row - common.in2_pad_add_rows;
				lane[tx].ori_col = lane[tx].col - common.in2_pad_add_cols;
				d_unique_d_in2_pad_cumv[lane[tx].ei_new] = d_unique_d_in2_sqr[lane[tx].ori_col*common.in2_sqr_rows+lane[tx].ori_row];
			}
			else{																							
				d_unique_d_in2_pad_cumv[lane[tx].ei_new] = 0;
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(14);
#endif
  // Source barrier phase 15: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_cols){
			lane[tx].pos_ori = lane[tx].ei_new*common.in2_pad_cumv_rows;
			lane[tx].sum = 0;
			for(lane[tx].position = lane[tx].pos_ori; lane[tx].position < lane[tx].pos_ori+common.in2_pad_cumv_rows; lane[tx].position = lane[tx].position + 1){
				d_unique_d_in2_pad_cumv[lane[tx].position] = d_unique_d_in2_pad_cumv[lane[tx].position] + lane[tx].sum;
				lane[tx].sum = d_unique_d_in2_pad_cumv[lane[tx].position];
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(15);
#endif
  // Source barrier phase 16: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_pad_cumv_sel_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_pad_cumv_sel_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_pad_cumv_sel_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_pad_cumv_sel_rows == 0){
				lane[tx].row = common.in2_pad_cumv_sel_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_pad_cumv_sel_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_pad_cumv_sel_collow - 1;
			d_unique_d_in2_pad_cumv_sel[lane[tx].ei_new] = d_unique_d_in2_pad_cumv[lane[tx].ori_col*common.in2_pad_cumv_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(16);
#endif
  // Source barrier phase 17: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub_cumh_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub_cumh_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub_cumh_rows == 0){
				lane[tx].row = common.in2_sub_cumh_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_pad_cumv_sel2_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_pad_cumv_sel2_collow - 1;
			d_unique_d_in2_sub_cumh[lane[tx].ei_new] = d_unique_d_in2_pad_cumv[lane[tx].ori_col*common.in2_pad_cumv_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(17);
#endif
  // Source barrier phase 18: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_elem){
			d_unique_d_in2_sub_cumh[lane[tx].ei_new] = d_unique_d_in2_pad_cumv_sel[lane[tx].ei_new] - d_unique_d_in2_sub_cumh[lane[tx].ei_new];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(18);
#endif
  // Source barrier phase 19: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_rows){
			lane[tx].pos_ori = lane[tx].ei_new;
			lane[tx].sum = 0;
			for(lane[tx].position = lane[tx].pos_ori; lane[tx].position < lane[tx].pos_ori+common.in2_sub_cumh_elem; lane[tx].position = lane[tx].position + common.in2_sub_cumh_rows){
				d_unique_d_in2_sub_cumh[lane[tx].position] = d_unique_d_in2_sub_cumh[lane[tx].position] + lane[tx].sum;
				lane[tx].sum = d_unique_d_in2_sub_cumh[lane[tx].position];
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(19);
#endif
  // Source barrier phase 20: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub_cumh_sel_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub_cumh_sel_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub_cumh_sel_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub_cumh_sel_rows == 0){
				lane[tx].row = common.in2_sub_cumh_sel_rows - 1;
				lane[tx].col = lane[tx].col - 1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_sub_cumh_sel_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_sub_cumh_sel_collow - 1;
			d_unique_d_in2_sub_cumh_sel[lane[tx].ei_new] = d_unique_d_in2_sub_cumh[lane[tx].ori_col*common.in2_sub_cumh_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(20);
#endif
  // Source barrier phase 21: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in2_sub2_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in2_sub2_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in2_sub2_rows == 0){
				lane[tx].row = common.in2_sub2_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = lane[tx].row + common.in2_sub_cumh_sel2_rowlow - 1;
			lane[tx].ori_col = lane[tx].col + common.in2_sub_cumh_sel2_collow - 1;
			d_unique_d_in2_sqr_sub2[lane[tx].ei_new] = d_unique_d_in2_sub_cumh[lane[tx].ori_col*common.in2_sub_cumh_rows+lane[tx].ori_row];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(21);
#endif
  // Source barrier phase 22: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			d_unique_d_in2_sqr_sub2[lane[tx].ei_new] = d_unique_d_in2_sub_cumh_sel[lane[tx].ei_new] - d_unique_d_in2_sqr_sub2[lane[tx].ei_new];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(22);
#endif
  // Source barrier phase 23: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			lane[tx].temp = d_unique_d_in2_sub2[lane[tx].ei_new];
			lane[tx].temp2 = d_unique_d_in2_sqr_sub2[lane[tx].ei_new] - (lane[tx].temp * lane[tx].temp / common.in_elem);
			if(lane[tx].temp2 < 0){
				lane[tx].temp2 = 0;
			}
			d_unique_d_in2_sqr_sub2[lane[tx].ei_new] = sqrt(lane[tx].temp2);
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(23);
#endif
  // Source barrier phase 24: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_sqr_elem){
			lane[tx].temp = d_in[lane[tx].ei_new];
			d_unique_d_in_sqr[lane[tx].ei_new] = lane[tx].temp * lane[tx].temp;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(24);
#endif
  // Source barrier phase 25: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_cols){
			lane[tx].sum = 0;
			for(lane[tx].i = 0; lane[tx].i < common.in_rows; lane[tx].i++){
				lane[tx].sum = lane[tx].sum + d_in[lane[tx].ei_new*common.in_rows+lane[tx].i];
			}
			d_in_partial_sum[lane[tx].ei_new] = lane[tx].sum;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(25);
#endif
  // Source barrier phase 26: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_sqr_rows){
			lane[tx].sum = 0;
			for(lane[tx].i = 0; lane[tx].i < common.in_sqr_cols; lane[tx].i++){
				lane[tx].sum = lane[tx].sum + d_unique_d_in_sqr[lane[tx].ei_new+common.in_sqr_rows*lane[tx].i];
			}
			d_in_sqr_partial_sum[lane[tx].ei_new] = lane[tx].sum;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(26);
#endif
  // Source barrier phase 27: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
if(tx == 0){
			d_in_final_sum[0] = 0;
			for(lane[tx].i = 0; lane[tx].i<common.in_cols; lane[tx].i++){
				d_in_final_sum[0] = d_in_final_sum[0] + d_in_partial_sum[lane[tx].i];
			}
		}else if(tx == 1){
			d_in_sqr_final_sum[0] = 0;
			for(lane[tx].i = 0; lane[tx].i<common.in_sqr_cols; lane[tx].i++){
				d_in_sqr_final_sum[0] = d_in_sqr_final_sum[0] + d_in_sqr_partial_sum[lane[tx].i];
			}
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(27);
#endif
  // Source barrier phase 28: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
if(tx == 0){
			lane[tx].mean = d_in_final_sum[0] / common.in_elem;													
			lane[tx].mean_sqr = lane[tx].mean * lane[tx].mean;
			lane[tx].variance  = (d_in_sqr_final_sum[0] / common.in_elem) - lane[tx].mean_sqr;							
			lane[tx].deviation = sqrt(lane[tx].variance);																
			d_denomT[0] = sqrt((float)(common.in_elem-1))*lane[tx].deviation;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(28);
#endif
  // Source barrier phase 29: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			d_unique_d_in2_sqr_sub2[lane[tx].ei_new] = d_unique_d_in2_sqr_sub2[lane[tx].ei_new] * d_denomT[0];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(29);
#endif
  // Source barrier phase 30: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.conv_elem){
			d_unique_d_conv[lane[tx].ei_new] = d_unique_d_conv[lane[tx].ei_new] - d_unique_d_in2_sub2[lane[tx].ei_new] * d_in_final_sum[0] / common.in_elem;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(30);
#endif
  // Source barrier phase 31: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in2_sub2_elem){
			d_unique_d_in2_sqr_sub2[lane[tx].ei_new] = d_unique_d_conv[lane[tx].ei_new] / d_unique_d_in2_sqr_sub2[lane[tx].ei_new];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(31);
#endif
  // Source barrier phase 32: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].cent = common.sSize + common.tSize + 1;
		if(frame_no == 0){
			lane[tx].tMask_row = lane[tx].cent + d_unique_d_Row[d_unique_point_no] - d_unique_d_Row[d_unique_point_no] - 1;
			lane[tx].tMask_col = lane[tx].cent + d_unique_d_Col[d_unique_point_no] - d_unique_d_Col[d_unique_point_no] - 1;
		}
		else{
			lane[tx].pointer = d_unique_point_no*common.no_frames+frame_no-1;
			lane[tx].tMask_row = lane[tx].cent + d_unique_d_tRowLoc[lane[tx].pointer] - d_unique_d_Row[d_unique_point_no] - 1;
			lane[tx].tMask_col = lane[tx].cent + d_unique_d_tColLoc[lane[tx].pointer] - d_unique_d_Col[d_unique_point_no] - 1;
		}
		lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.tMask_elem){
			lane[tx].location = lane[tx].tMask_col*common.tMask_rows + lane[tx].tMask_row;
			if(lane[tx].ei_new==lane[tx].location){
				d_unique_d_tMask[lane[tx].ei_new] = 1;
			}
			else{
				d_unique_d_tMask[lane[tx].ei_new] = 0;
			}
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(32);
#endif
  // Source barrier phase 33: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.mask_conv_elem){
			lane[tx].ic = (lane[tx].ei_new+1) % common.mask_conv_rows;												
			lane[tx].jc = (lane[tx].ei_new+1) / common.mask_conv_rows + 1;											
			if((lane[tx].ei_new+1) % common.mask_conv_rows == 0){
				lane[tx].ic = common.mask_conv_rows;
				lane[tx].jc = lane[tx].jc-1;
			}
			lane[tx].j = lane[tx].jc + common.mask_conv_joffset;
			lane[tx].jp1 = lane[tx].j + 1;
			if(common.mask_cols < lane[tx].jp1){
				lane[tx].ja1 = lane[tx].jp1 - common.mask_cols;
			}
			else{
				lane[tx].ja1 = 1;
			}
			if(common.tMask_cols < lane[tx].j){
				lane[tx].ja2 = common.tMask_cols;
			}
			else{
				lane[tx].ja2 = lane[tx].j;
			}
			lane[tx].i = lane[tx].ic + common.mask_conv_ioffset;
			lane[tx].ip1 = lane[tx].i + 1;
			if(common.mask_rows < lane[tx].ip1){
				lane[tx].ia1 = lane[tx].ip1 - common.mask_rows;
			}
			else{
				lane[tx].ia1 = 1;
			}
			if(common.tMask_rows < lane[tx].i){
				lane[tx].ia2 = common.tMask_rows;
			}
			else{
				lane[tx].ia2 = lane[tx].i;
			}
			lane[tx].s = 0;
			for(lane[tx].ja=lane[tx].ja1; lane[tx].ja<=lane[tx].ja2; lane[tx].ja++){
				lane[tx].jb = lane[tx].jp1 - lane[tx].ja;
				for(lane[tx].ia=lane[tx].ia1; lane[tx].ia<=lane[tx].ia2; lane[tx].ia++){
					lane[tx].ib = lane[tx].ip1 - lane[tx].ia;
					lane[tx].s = lane[tx].s + d_unique_d_tMask[common.tMask_rows*(lane[tx].ja-1)+lane[tx].ia-1] * 1;
				}
			}
			d_unique_d_mask_conv[lane[tx].ei_new] = d_unique_d_in2_sqr_sub2[lane[tx].ei_new] * lane[tx].s;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(33);
#endif
  // Source barrier phase 34: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.mask_conv_rows){
			for(lane[tx].i=0; lane[tx].i<common.mask_conv_cols; lane[tx].i++){
				lane[tx].largest_coordinate_current = lane[tx].ei_new*common.mask_conv_rows+lane[tx].i;
				lane[tx].largest_value_current = fabs(d_unique_d_mask_conv[lane[tx].largest_coordinate_current]);
				if(lane[tx].largest_value_current > lane[tx].largest_value){
					lane[tx].largest_coordinate = lane[tx].largest_coordinate_current;
					lane[tx].largest_value = lane[tx].largest_value_current;
				}
			}
			d_par_max_coo[lane[tx].ei_new] = lane[tx].largest_coordinate;
			d_par_max_val[lane[tx].ei_new] = lane[tx].largest_value;
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(34);
#endif
  // Source barrier phase 35: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
if(tx == 0){
			for(lane[tx].i = 0; lane[tx].i < common.mask_conv_rows; lane[tx].i++){
				if(d_par_max_val[lane[tx].i] > lane[tx].fin_max_val){
					lane[tx].fin_max_val = d_par_max_val[lane[tx].i];
					lane[tx].fin_max_coo = d_par_max_coo[lane[tx].i];
				}
			}
			lane[tx].largest_row = (lane[tx].fin_max_coo+1) % common.mask_conv_rows - 1;											
			lane[tx].largest_col = (lane[tx].fin_max_coo+1) / common.mask_conv_rows;												
			if((lane[tx].fin_max_coo+1) % common.mask_conv_rows == 0){
				lane[tx].largest_row = common.mask_conv_rows - 1;
				lane[tx].largest_col = lane[tx].largest_col - 1;
			}
			lane[tx].largest_row = lane[tx].largest_row + 1;																	
			lane[tx].largest_col = lane[tx].largest_col + 1;																	
			lane[tx].offset_row = lane[tx].largest_row - common.in_rows - (common.sSize - common.tSize);
			lane[tx].offset_col = lane[tx].largest_col - common.in_cols - (common.sSize - common.tSize);
			lane[tx].pointer = d_unique_point_no*common.no_frames+frame_no;
			d_unique_d_tRowLoc[lane[tx].pointer] = d_unique_d_Row[d_unique_point_no] + lane[tx].offset_row;
			d_unique_d_tColLoc[lane[tx].pointer] = d_unique_d_Col[d_unique_point_no] + lane[tx].offset_col;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(35);
#endif
}
if (frame_no != 0 && (frame_no)%10 == 0) {
  // Source barrier phase 36: complete all lanes before next phase.
  for (int tx = 0; tx < NUMBER_THREADS; ++tx) {
lane[tx].loc_pointer = d_unique_point_no*common.no_frames+frame_no;
		d_unique_d_Row[d_unique_point_no] = d_unique_d_tRowLoc[lane[tx].loc_pointer];
		d_unique_d_Col[d_unique_point_no] = d_unique_d_tColLoc[lane[tx].loc_pointer];
		lane[tx].ei_new = tx;
		while(lane[tx].ei_new < common.in_elem){
			lane[tx].row = (lane[tx].ei_new+1) % common.in_rows - 1;												
			lane[tx].col = (lane[tx].ei_new+1) / common.in_rows + 1 - 1;											
			if((lane[tx].ei_new+1) % common.in_rows == 0){
				lane[tx].row = common.in_rows - 1;
				lane[tx].col = lane[tx].col-1;
			}
			lane[tx].ori_row = d_unique_d_Row[d_unique_point_no] - 25 + lane[tx].row - 1;
			lane[tx].ori_col = d_unique_d_Col[d_unique_point_no] - 25 + lane[tx].col - 1;
			lane[tx].ori_pointer = lane[tx].ori_col*common.frame_rows+lane[tx].ori_row;
			d_in[lane[tx].ei_new] = common.alpha*d_in[lane[tx].ei_new] + (1-common.alpha)*frame[lane[tx].ori_pointer];
			lane[tx].ei_new = lane[tx].ei_new + NUMBER_THREADS;
		}
  }
#ifdef HEARTWALL_AUDIT
  HEARTWALL_AUDIT(36);
#endif
}


