"""Tests for the scoring module."""

import numpy as np

from medlp.cdr import CDRAnnotation, PairCDRAnnotation
from medlp.descriptors import StructuralDescriptors
from medlp.igblast import IgBlastResult
from medlp.score import ScoredAntibody, score_antibody


class TestScoreAntibody:
    def _make_basic_inputs(self):
        sample_id = "testAb"
        sequences = {
            "testAb_VL": "DIQMTQSPSSLSASVGDRVTITC",
            "testAb_VH": "EVQLVESGGGLVQPGGSLRLSCAA",
        }
        descriptors = StructuralDescriptors(
            BSA_LC_HC=1500.0,
            pro_pI_3D=7.5,
            dip_hyd_ratio=0.3,
            patch_ratio=0.2,
            HI=-0.1,
        )
        cdr = PairCDRAnnotation(
            light=CDRAnnotation(chain_name="testAb_VL", chain_type="light", CDR1="QSISS", CDR2="AS", CDR3="QQYGS"),
            heavy=CDRAnnotation(chain_name="testAb_VH", chain_type="heavy", CDR1="GFTFSS", CDR2="ISGS", CDR3="ARDY"),
        )
        igblast = IgBlastResult(
            humanness_light=85.0,
            humanness_heavy=80.0,
            germline_light="IGKV1-39*01",
            germline_heavy="IGHV3-23*01",
            average_humanness=82.5,
        )
        return sample_id, sequences, descriptors, cdr, igblast

    def test_basic_scoring(self):
        sample_id, sequences, descriptors, cdr, igblast = self._make_basic_inputs()
        result = score_antibody(
            sample_id,
            sequences,
            descriptors,
            cdr,
            igblast,
            tango_result=None,
            netmhcii_result=None,
        )
        assert isinstance(result, ScoredAntibody)
        assert result.sample_id == "testAb"
        df = result.to_dataframe()
        assert df.iloc[0]["name"] == "testAb"
        assert df.iloc[0]["BSA_LC_HC"] == 1500.0
        assert df.iloc[0]["average_humanness"] == 82.5
        assert np.isnan(df.iloc[0]["total_agg"])
        assert np.isnan(df.iloc[0]["total_immuno"])

    def test_chem_liabilities_nonnegative(self):
        sample_id, sequences, descriptors, cdr, igblast = self._make_basic_inputs()
        result = score_antibody(
            sample_id,
            sequences,
            descriptors,
            cdr,
            igblast,
            tango_result=None,
            netmhcii_result=None,
        )
        df = result.to_dataframe()
        assert df.iloc[0]["chem_liabilities"] >= 0
