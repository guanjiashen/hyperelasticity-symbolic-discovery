"""Keep material-phase timings correct with and without contact columns."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_fe_suite import timers


class TimerTests(unittest.TestCase):
    def read(self,header,wall,cpu):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'CASE_0001.out').write_text(
                '** CPU USER TIME **\n#PROC '+header+'\n1 '+cpu+'\n'
                '** ELAPSED TIME **\n#PROC '+header+'\n1 '+wall+'\n'
                'TOTAL NUMBER OF CYCLES : 40002\n# 001 ENGINE RUNTIME = 12.5s\n')
            return timers(path)

    def test_contact_and_noncontact_headers(self):
        for header,wall,cpu in (
            ('ELEMENT KINCOND INTEG IO T0 ASM RESOL','2 3 4 5 6 7 12','8 9 10 11 12 13 48'),
            ('CONTSORT CONTFOR ELEMENT KINCOND INTEG IO T0 ASM RESOL',
             '99 98 2 3 4 5 6 7 12','97 96 8 9 10 11 12 13 48')):
            with self.subTest(header=header):
                result=self.read(header,wall,cpu)
                self.assertEqual(result,dict(cycles=40002,engine_wall_s=12.5,
                    element_wall_s=2,element_cpu_user_s=8,
                    engine_resol_wall_s=12,engine_resol_cpu_user_s=48))

    def test_incomplete_or_missing_phase_columns_are_rejected(self):
        for header,values in [('ELEMENT RESOL','1'),('CONTSORT RESOL','1 2')]:
            with self.subTest(header=header),self.assertRaises(ValueError):
                self.read(header,values,values)


if __name__=='__main__':unittest.main()
