"""Create three synthetic MR DICOM files for testing upload only; not patient MRI."""
from pathlib import Path
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

out = Path(__file__).resolve().parent / "data" / "demo_upload"
out.mkdir(parents=True, exist_ok=True)
study_uid, series_uid, frame_uid = (generate_uid() for _ in range(3))
y, x = np.mgrid[-64:64, -64:64]
for i in range(3):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(out / f"slice_{i+1}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid
    ds.PatientID = "SYNTHETIC-DEMO"
    ds.PatientName = "Synthetic^Demo"
    ds.PatientIdentityRemoved = "YES"
    ds.Modality = "MR"
    ds.StudyDate = "20000101"
    ds.SeriesDescription = "Synthetic phantom - upload test only"
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.InstanceNumber = i + 1
    ds.Rows = ds.Columns = 128
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 2.0
    ds.ImagePositionPatient = [0.0, 0.0, float(i * 2)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    pixels = np.where((x/42)**2 + (y/49)**2 < 1, 1000 + 150*i, 0)
    ds.PixelData = pixels.astype('<u2').tobytes()
    ds.save_as(out / f"slice_{i+1}.dcm", enforce_file_format=True)
print(f"Created 3 synthetic upload-test DICOM files in: {out}")
