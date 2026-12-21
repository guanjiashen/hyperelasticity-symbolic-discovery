"""Instrument the CalculiX 2.23 SPOOLES call in a separate build directory."""
import subprocess

def insert_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one insertion site: {old}")
    return source.replace(old, new)


CAPTURE = '''
            /* Output-only capture of the fixed implicit C3D6 study system. */
            FILE *system_dump=NULL;
            if (*nmethod==4 && *iexpl==0 && *mortar==-2 && nasym==0 &&
                symmetryflag==0 && inputformat==0 &&
                alpha[0]==0. && idamping==0 && iinc>=125 && iinc<=128) {
              system_dump=fopen("newton_system.bin","ab");
              if (system_dump==NULL) {perror("newton_system.bin"); exit(1);}
              const int metadata[8]={iinc,icutb,iit,neq[0],nzs[0],mt,symmetryflag,inputformat};
              const double controls[4]={time,dtime,bet,sigma};
              fwrite(metadata,sizeof(int),8,system_dump);
              fwrite(controls,sizeof(double),4,system_dump);
              fwrite(icol,sizeof(ITG),neq[0],system_dump);
              fwrite(irow,sizeof(ITG),nzs[0],system_dump);
              fwrite(nactdofinv,sizeof(ITG),neq[0],system_dump);
              fwrite(ad,sizeof(double),neq[0],system_dump);
              fwrite(au,sizeof(double),nzs[0],system_dump);
              fwrite(adb,sizeof(double),neq[0],system_dump);
              fwrite(aub,sizeof(double),nzs[0],system_dump);
              fwrite(b,sizeof(double),neq[0],system_dump);
            }
'''


def build(directory, core, increment):
    upstream = core / 'nonlingeo.c'
    call = '''\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);'''
    source = upstream.read_text()
    assert source.count(call) == 1
    observed = directory / upstream.name
    observed.write_text(source.replace(call, CAPTURE.replace("iinc>=125 && iinc<=128", f"iinc=={increment}") + call + '''
            if (system_dump!=NULL) {
              fwrite(b,sizeof(double),neq[0],system_dump);
              fclose(system_dump);
            }'''))
    obj = directory / 'nonlingeo.o'
    binary = directory / 'ccx_system_capture'
    commands = [
        ['gcc', '-O3', '-fopenmp', '-I/usr/include/spooles', '-DARCH=Linux',
         '-DSPOOLES', '-DARPACK', '-DMATRIXSTORAGE', '-DNETWORKOUT',
         '-DCALCULIX_EXTERNAL_BEHAVIOURS_SUPPORT', '-I', str(core),
         '-c', str(observed), '-o', str(obj)],
        ['gfortran', '-O3', '-fopenmp', '-o', str(binary),
         str(core / 'ccx_2.23.o'), str(obj),
         *(str(directory / filename) for filename in
           ('invariant_models.o', 'material_kernel.o', 'umat_user.o')),
         str(core / 'ccx_2.23.a'), '-lspooles', '-larpack', '-llapack',
         '-lblas', '-lpthread', '-lm', '-ldl'],
    ]
    with (directory / 'build.log').open('w') as log:
        for command in commands:
            print(command, file=log, flush=True)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return binary
