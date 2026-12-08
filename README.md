
**Functions:** `cmdLine_lst_vector.exe`
Converts the LST file created by the MPAWIN3 multichannel system to recreate the maps in hdf5 format. 
It extracts ASCII files and converts them to hdf5 format.

**Usage:**
`cmdLine_lst_vector.exe <arg1: type of extraction 'maps' or 'spectra'> <arg2: path of LST file> [<arg3: path of one ASCII spectra>]`

arg3 is required for `spectra`. For `maps` it is optional: without it, the HDF5 file is not copied to the `HDF5_maps_files` folder.

**Example:**
`cmdLine_lst_vector.exe maps "C:\Data\2025\test_IBIL\lst\20250630_0029_OBJ_SRV-1_IBA.lst" “C:\Data\2025\test_IBIL\20250630_SRV-1\20250630_0001_STD_SRV-1_IBA.x0"`

The file `config_lst2hdf5.ini` allows you to:
- Define the number of channels for each type of analysis (PIXE, RBS, GAMMA).
- Specify on which multichannel ADC the X & Y coordinates are recorded (`Coord_X` & `Coord_Y` in `[CFG_MPAWIN]`).
- List the ASCII spectra extensions read in `spectra` mode (`[LST_EXT_ASCII]`).

For maps, the detectors are **detected from the data**: an ADC is extracted if it has events in the LST file,
whatever its name or `OFF` in `[CFG_MPAWIN]`. A PIXE sum (X13, X14, X34, X134) is written only if all its detectors have data.
A missing section of the `.ini` is replaced by default values (with a warning in the log).

**Functions:**

- **Hdf5 for spot analyses, arg2=spectra (standard and batch):**
    - Two hdf5 files are automatically created at the end of the analyses, corresponding respectively to analyses defined as a standard ("standard") and those on objects/samples ("batch").
    - The Python program will read the ASCII files (x0, x1, x2, … rbs150, g70, …) to create the hdf5 datasets and extract metadata from the lst file.
    - Naming convention: `"date_projectname_standard_IBA.hdf5"` e.g., `20250630_SRV-1_standard_IBA.hdf5`
    - Naming convention: `"date_projectname_batch_IBA.hdf5"` e.g., `20250630_SRV-1_batch_IBA.hdf5`

- **Hdf5 for imaging/mappings, arg2=maps (standard and batch):**
    - For each map, one hdf5 file is automatically created from the lst (mpawin) file on the acquisition PC (MPA4-ACQ) then copied to the "HDF5_maps_files" folder on NAS3-AGLAE.
    - Naming convention: `"name of the lst file.hdf5"` e.g., `20250630_0029_OBJ_SRV-1_IBA.hdf5`
      (with binning: `"name of the lst file_X2_Y2.hdf5"`).
    - Each detector is a dataset `<detector>/maps` of shape (Y, X, channels), written pass by pass.
      The LST events are decoded one by one: each event carries its own X and Y, so the scan direction does not matter.

- **Special case: IBIL.**
    - For now, the IBIL Labview program records the maps in EDF format.
    - When creating the hdf5 file, my Python program will search for the IBIL folder (within the user's folder) containing the EDF files in order to read them and add the IBIL dataset to the hdf5 file along with the other maps.
