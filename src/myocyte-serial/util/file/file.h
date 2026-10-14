#define fp float

//  WRITE FUNCTION

void write_file(
    const char* filename,
    fp* input, 
    int data_rows, 
    int data_cols, 
    int major,
    int data_range);

//  READ FUNCTION

int read_file(
    const char* filename,
    fp* input,
    int data_rows, 
    int data_cols,
    int major,
    int legacy_parameter_tail = 0);

