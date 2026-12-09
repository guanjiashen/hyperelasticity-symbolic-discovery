#!/usr/bin/env python3
"""Link a CalculiX 2.23 core with the native material and optional diagnostics."""
from pathlib import Path
import argparse, subprocess, hashlib, json, time

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sources',nargs='+',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
parser.add_argument('--core-dir',type=Path,required=True)
parser.add_argument('--instrumentation', choices=['accepted_states', 'newton_mapping'])
args=parser.parse_args()
base=Path(__file__).resolve().parent
core=args.core_dir.resolve()
output=args.output.resolve()
if output.exists():
    parser.error(f'Output already exists: {output}')
output.parent.mkdir(parents=True,exist_ok=True)
build=output.parent/(output.name+'_objects')
build.mkdir(parents=True,exist_ok=True)
flags=['-O3','-fopenmp','-ffree-line-length-none','-fallow-argument-mismatch']
libs=['-lspooles','-larpack','-llapack','-lblas','-lpthread','-lm','-ldl']
commands=[]
objects=[]
sources=[p.resolve() for p in args.sources]
if len({p.stem for p in sources})!=len(sources):
    raise ValueError('Source filenames must have unique stems.')
record={'version':'CalculiX2.23','sources':[{'path':str(p),'sha256':sha(p)} for p in sources],
        'core_archive_sha256':sha(core/'ccx_2.23.a'),
        'core_main_sha256':sha(core/'ccx_2.23.o'),'flags':flags,'libraries':libs,
        'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
log=output.with_suffix('.build.log')
with log.open('w') as stream:
    for source in sources:
        obj=build/(source.stem+'.o')
        command=['gfortran',*flags,'-J',str(build),'-I',str(build),'-c',str(source),'-o',str(obj)]
        commands.append(command)
        stream.write('COMMAND '+repr(command)+'\n');stream.flush()
        subprocess.run(command,cwd=build,stdout=stream,stderr=subprocess.STDOUT,check=True)
        objects.append(obj)
    if args.instrumentation:
        from shutil import copyfile
        patch_file=base/(args.instrumentation+'.patch')
        names=['nonlingeo']
        if args.instrumentation=='newton_mapping':
            names.append('checkconvergence')
        for name in names:
            copyfile(core/(name+'.c'),build/(name+'.c'))
        commands.append(['patch','--batch','--forward','-p1','--input',str(patch_file)])
        subprocess.run(commands[-1],cwd=build,stdout=stream,stderr=subprocess.STDOUT,check=True)
        cflags=['-O3','-fopenmp','-I/usr/include/spooles','-I',str(core),
                '-DARCH=Linux','-DSPOOLES','-DARPACK','-DMATRIXSTORAGE',
                '-DNETWORKOUT','-DCALCULIX_EXTERNAL_BEHAVIOURS_SUPPORT']
        for name in names:
            obj=build/(name+'.o')
            command=['gcc',*cflags,'-c',str(build/(name+'.c')),'-o',str(obj)]
            commands.append(command)
            stream.write('COMMAND '+repr(command)+'\n');stream.flush()
            subprocess.run(command,cwd=build,stdout=stream,stderr=subprocess.STDOUT,check=True)
            objects.append(obj)
        record['instrumentation_sha256']=sha(patch_file)
    command=['gfortran','-O3','-fopenmp','-o',str(output),str(core/'ccx_2.23.o'),*[str(o) for o in objects],str(core/'ccx_2.23.a'),*libs]
    commands.append(command)
    stream.write('COMMAND '+repr(command)+'\n');stream.flush()
    subprocess.run(command,cwd=build,stdout=stream,stderr=subprocess.STDOUT,check=True)
record.update(commands=commands,binary_path=str(output),binary_sha256=sha(output),
              objects=[{'path':str(o),'sha256':sha(o)} for o in objects],
              finish_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
manifest=output.with_suffix('.manifest.json')
manifest.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'binary':str(output),'sha256':record['binary_sha256'],'manifest':str(manifest)},indent=2))
