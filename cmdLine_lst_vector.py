#/*##########################################################################
#
# The AGLAE conversion functions
#
# Copyright (c) 2025 Laurent Pichon
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
#############################################################################*/
__author__ = "Laurent Pichon"
__contact__ = "laurent.pichon@culture.gouv.fr"
__license__ = "MIT"
__copyright__ = "Laurent Pichon"

import h5py, re
import numpy as np
import sys, os
import shutil
import threading
import queue
from time import perf_counter
import configparser
import fnmatch
from PIL import Image
#import EdfFile # Import EdfFile for EDF file handling
from PyPIX_IO import EDFStack # Import EDFStack for EDF stack handling
import logging
from logging.handlers import RotatingFileHandler



LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
log_path = os.path.join(LOG_DIR, "appli.log")

# Crée le handler avec rotation
handler = RotatingFileHandler(
    log_path,
    maxBytes=10 * 1024 * 1024,  # 10 Mo max par fichier
    backupCount=10,              # Garde 10 fichiers de backup (appli.log.1 à .10)
    encoding="utf-8"
)

formatter = logging.Formatter(
    fmt='%(asctime)s | %(message)s',
    datefmt='%d/%m/%Y %H:%M:%S'
)

handler.setFormatter(formatter)


log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
log.addHandler(handler)




class AGLAEfunction(object):
    """AGLAE conversion functions for handling HDF5 files and metadata."""
    _FILE_LOCK_1 = threading.Lock()
    # Sommes PIXE combinées : n° (nom via ret_adc_name) -> (ADC à sommer, ADC dont on reprend les métadonnées)
    # ADC PIXE : 0=X1, 1=X2, 2=X3, 3=X4, 4=X0
    COMBINED_PIXE = {
        134: ([0, 2, 3], 0),  # X1+X3+X4
        13:  ([0, 2], 0),     # X1+X3
        14:  ([0, 3], 0),     # X1+X4
        34:  ([2, 3], 2),     # X3+X4
    }

        
    @staticmethod
    def binning(data, bin_x = 2, bin_y = 2):
        """Somme les pixels par blocs de bin_y (lignes) x bin_x (colonnes).
        data : numpy (Y, X, canaux) -> axe 0 = Y, axe 1 = X.
        Si Y ou X n'est pas divisible par le facteur, les dernières lignes/colonnes sont ignorées."""
        n_y, n_x, n_ch = data.shape
        n_y_bin, n_x_bin = n_y // bin_y, n_x // bin_x
        if n_y % bin_y or n_x % bin_x:
            log.warning("Binning X%s Y%s : taille (Y=%s, X=%s) non divisible, %s ligne(s) et %s colonne(s) ignorée(s)",
                        bin_x, bin_y, n_y, n_x, n_y % bin_y, n_x % bin_x)
        data = data[:n_y_bin * bin_y, :n_x_bin * bin_x, :]
        data_reshaped = data.reshape(n_y_bin, bin_y, n_x_bin, bin_x, n_ch)
        return data_reshaped.sum(axis=(1, 3), dtype=np.uint32)

    @staticmethod
    def map_hdf5_filename(path_lst, bin_x=1, bin_y=1):
        """Chemin du fichier HDF5 des cartes : 'nom.hdf5' ou 'nom_X2_Y2.hdf5' si binning."""
        root = os.path.splitext(path_lst)[0]
        if bin_x > 1 or bin_y > 1:
            return root + "_X" + str(bin_x) + "_Y" + str(bin_y) + ".hdf5"
        return root + ".hdf5"

    @staticmethod
    def write_hdf5_metadata(Path_lst, dict_glob_metadata, bin_x=1, bin_y=1):
        """Write metadata to an HDF5 file (le même fichier que les cartes)."""
        newdestfile1 = AGLAEfunction.map_hdf5_filename(Path_lst, bin_x, bin_y)

        with h5py.File(newdestfile1, 'a') as f:
            for old_group in ("Experimental parameters", "stack/detector"):
                if old_group in f:
                    del f[old_group]
            root = f['/']
            for exp_attr in dict_glob_metadata:
                root.attrs[exp_attr] = dict_glob_metadata[exp_attr]

    @staticmethod
    def ibil_To_hdf5(path_edf, detname, path_lst, adc_metadata_arr, bin_x=1, bin_y=1):
        """Write data to HDF5 file from a .edf file."""
        metadata_one_adc= adc_metadata_arr[12]  # Assuming 12 is the index for IBIL metadata
        #edfout = EdfFile(edfpath)
        stack = EDFStack.EDFStack()
        stack.loadIndexedStack(path_edf)
        AGLAEfunction.feed_hdf5_map(stack.data, path_lst, "IBIL", 0, bin_factor_x=bin_x, bin_factor_y=bin_y, dict_metadata_one_adc=metadata_one_adc)
   

    @staticmethod
    def create_empty_prj_hdf5(filename: str, group_name="Global", file_lock=_FILE_LOCK_1):
        '''Create an empty HDF5 file with a group'''
        with file_lock:
            with h5py.File(filename, 'a') as h5file:
                subgroup = h5file.require_group(group_name)

    @staticmethod
    def metadata_prj_hdf5(filename: str, group_name:str, dict_glob_metadata:dict, file_lock=_FILE_LOCK_1):
        '''Create an empty HDF5 file with a group'''
        with file_lock:
            with h5py.File(filename, 'a') as h5file:
                grp = h5file.require_group(group_name)
                for exp_attr in dict_glob_metadata:
                     grp.attrs[exp_attr] = dict_glob_metadata[exp_attr]
                     
                #grp.attrs["Date"] = datetime.now().strftime('%d/%m/%Y')
    


    @staticmethod
    def feed_image_video_hdf5(img_name:str,filename, path_image_dir:str,path_image_video:str,group_name="Screen_capture", file_lock=_FILE_LOCK_1):
        '''Feed an HDF5 file with the video image'''
        with file_lock: 
            with h5py.File(filename, 'a') as h5file:
                group = h5file.require_group(group_name)
                path_img_to_read = os.path.join(path_image_dir, path_image_video[0])
                raw_img = Image.open(path_img_to_read)  # Conversion PIL -> NumPy
                resized_image = raw_img.resize((int(raw_img.width/2),int(raw_img.height/2)))
                rgb_image = resized_image.convert("RGB")
                img = np.array(rgb_image)
                #dataset_name = path_image_video[0].split(".")[0]
                dataset_name = img_name
                try:
                    dataset = group.create_dataset(dataset_name, data=img, compression="gzip", compression_opts=9)
                except:
                    del group[dataset_name]
                    dataset = group.create_dataset(dataset_name, data=img, compression="gzip", compression_opts=9)

                dataset.attrs["CLASS"] = np.bytes_("IMAGE")           # Type de dataset
                dataset.attrs["IMAGE_VERSION"] = np.bytes_("1.2")     # Version du format
                dataset.attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE_TRUECOLOR")  # Type de couleur

    @staticmethod
    def feed_image_hdf5(filename, image_path, path_image_dir:str, group_name="Screen_capture", file_lock=_FILE_LOCK_1):
        '''Feed an HDF5 file with an image'''
        with file_lock: 
            with h5py.File(filename, 'a') as h5file:
                group = h5file.require_group(group_name)
            
                try:
                    subgroup = group.create_group("screen_capture")
                except:
                    subgroup = group.get("screen_capture")

                for img1 in image_path:
                    dataset_name = img1.split(".")[0]
                    path_img_to_read = os.path.join(path_image_dir, img1)
                    raw_img = Image.open(path_img_to_read)  # Conversion PIL -> NumPy
                    #resized_image = raw_img.resize((int(raw_img.width/2),int(raw_img.height/2)))
                    rgb_image = raw_img.convert("L")
                    img = np.array(rgb_image)  # Conversion PIL -> NumPy

                    try:
                        dataset = subgroup.create_dataset(dataset_name, data=img, compression="gzip", compression_opts=9)
                    except:
                        del subgroup[dataset_name]
                        dataset = subgroup.create_dataset(dataset_name, data=img, compression="gzip", compression_opts=9)
                    # Métadonnées obligatoires pour HDFView 
                    dataset.attrs["CLASS"] = np.bytes_("IMAGE")           # Type de dataset
                    dataset.attrs["IMAGE_VERSION"] = np.bytes_("1.2")     # Version du format
                    dataset.attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE_GRAYSCALE")  # Type de couleur
                    #dataset.attrs["IMAGE_MINMAXRANGE"] = np.array([0, 255], dtype=np.uint8)  # Gamme de valeurs

    @staticmethod
    def feed_existing_hdf5(filename, data, group_name="20250101_0001_STD", dataset_name="dataset", metadata_one_adc=dict, file_lock=_FILE_LOCK_1):
        '''Feed an existing HDF5 file with data'''
        with file_lock:
            with h5py.File(filename, 'a') as h5file:
                subgroup = h5file.require_group(group_name)
                try:
                    dset = subgroup.create_dataset(dataset_name, shape=np.shape(data), dtype=np.int32)
                    for exp_attr in metadata_one_adc:
                        dset.attrs[exp_attr] = metadata_one_adc[exp_attr]
                except:
                    del subgroup[dataset_name]
                    dset = subgroup.create_dataset(dataset_name, shape=np.shape(data), dtype=np.int32)
                    for exp_attr in metadata_one_adc:
                        dset.attrs[exp_attr] = metadata_one_adc[exp_attr]

                dset = h5file[f'{group_name}/{dataset_name}']
                dset[:] = data

   


    @staticmethod
    def feed_hdf5_map(mydata, Pathlst, detector, num_scan_y, bin_factor_x = 1,bin_factor_y = 1,dict_metadata_one_adc = None):
        """Ecrit (passe 0) ou ajoute (passes suivantes) la passe num_scan_y dans le dataset '<detector>/maps'.
        Si le détecteur n'a pas été écrit aux passes précédentes (aucun coup), les lignes manquantes
        sont remplies de zéros pour garder l'alignement Y."""
        if bin_factor_x > 1 or bin_factor_y > 1:
           mydata = AGLAEfunction.binning(data= mydata, bin_x= bin_factor_x, bin_y= bin_factor_y)
        newdestfile = AGLAEfunction.map_hdf5_filename(Pathlst, bin_factor_x, bin_factor_y)

        with h5py.File(newdestfile, 'a') as h5file:
            AGLAEfunction.write_map_dataset(h5file, mydata, detector, num_scan_y, dict_metadata_one_adc)

    @staticmethod
    def write_map_dataset(h5file, mydata, detector, num_scan_y, dict_metadata_one_adc=None):
        """Ecrit une passe (déjà binnée) dans '<detector>/maps' d'un fichier HDF5 déjà ouvert. Voir feed_hdf5_map."""
        if dict_metadata_one_adc is None:
            dict_metadata_one_adc = {}
        nb_rows = mydata.shape[0]
        rows_before = num_scan_y * nb_rows  # lignes déjà écrites par les passes précédentes

        group_name = detector
        dset = h5file.get(f'{group_name}/maps')

        append_ok = (num_scan_y != 0 and dset is not None
                     and dset.shape[1:] == mydata.shape[1:]
                     and dset.shape[0] <= rows_before)
        if append_ok:
            if dset.shape[0] < rows_before:
                log.warning("%s : passe(s) précédente(s) sans coups, %s ligne(s) remplie(s) de zéros",
                            detector, rows_before - dset.shape[0])
            dset.resize(rows_before + nb_rows, axis=0)  # zone ajoutée = fillvalue 0
            dset[rows_before:, :, :] = mydata
        else:
            if num_scan_y != 0:
                log.warning("%s : absent des passes 0..%s, lignes précédentes remplies de zéros",
                            detector, num_scan_y - 1)
            if group_name in h5file:
                del h5file[group_name]  # dataset d'un ancien traitement
            grp = h5file.require_group(group_name)
            dset = grp.create_dataset('maps', shape=(rows_before + nb_rows,) + mydata.shape[1:],
                                      dtype=np.uint32, maxshape=(None, None, None), chunks=True,
                                      compression="gzip", compression_opts=4, fillvalue=0)
            dset[rows_before:, :, :] = mydata
            for exp_attr in dict_metadata_one_adc:
                dset.attrs[exp_attr] = dict_metadata_one_adc[exp_attr]



    @staticmethod
    def search_ibil_folder(_path_ascii:str):
        """Search for the IBIL folder in the given path."""
        head_tail = os.path.split(_path_ascii)
        root_name = str.split(head_tail[1], sep='_')
        edf_folder = root_name[0] + "_" + root_name[1] + "_EDF"
        
        _path_ibil = os.path.join(head_tail[0], "IBIL")
        ibil_folder_founded = False
        if not os.path.exists(_path_ibil):
            print(f"Path does not exist: {_path_ibil}")
            return False,"none"
        else:
            print(f"Searching for IBIL folder in: {_path_ibil}")

            for root, dirs,files in os.walk(_path_ibil):
                for dir_name in dirs:
                    list_files_edf = fnmatch.filter(os.listdir(os.path.join(root, dir_name)), '*.edf')
                    if edf_folder in dir_name.upper():
                        path_edf= head_tail[0] + os.sep +"IBIL"+ os.sep + dir_name + os.sep + list_files_edf[0]
                        return True, path_edf

        if not ibil_folder_founded:
            print("IBIL folder not found.")
        return ibil_folder_founded,"none"

        # f = h5py.File('./Data/ReadLst_GZIP.hdf5', 'w')
      



    @staticmethod
    def open_header_lst(pathlst:str):
        """Open the header of a .lst file and extract metadata."""
        import os
        # pathlst = "E:/21mai0106.lst"
        tmpheader = ""
        para2 = ""
        header1 = list()
                
        indexadc = -1
        adc_readed = np.array([0,0,0,0,0,0,0,0,0,0,0,0],dtype=bool)
        head_tail = os.path.split(pathlst)  # Split le Path et le fichier
        root_text = os.path.splitext(head_tail[1])  # Split le fichier et ext
        dict_adc_metadata_arr = [{} for _ in range(20)]  # un dict distinct par ADC (np.full partagerait le même dict)
        dict_metadata_global = {}
        dict_metadata= {}
        toto = []
        end_adc = False
                
        datainname = root_text[0].split("_")
        if len(datainname) > 4:
            dateacq = datainname[0]
            num_analyse = datainname[1]
            objetacq = datainname[2]
            projetacq = datainname[3]
        else:
            dateacq = "?"
            objetacq = "?"
            projetacq = "?"

        t =0
        det_aglae = ["X0", "X1", "X3", "X4", "X10", "X11", "X12", "X13", "RBS", "RBS150", "RBS135",
                     "GAMMA", "GAMMA70", "GAMMA20", "IBIL", "FORS"]
        
        with open(pathlst, "r",errors='ignore') as file_lst:
            import os
            size_lst = os.path.getsize(pathlst)
            fin_header =False
            while fin_header ==False: 
                tmpheader = file_lst.readline()
                t+=1
                if t == 495:
                     t=t
                else:
                    t=t           
                # Map size:1280,1280,64,64,0,2564,100000_
                if "[ORS" in str.upper(tmpheader) or "[MAP" in str.upper(tmpheader): # Fin lecture ADC
                    end_adc = True


                if "[ADC" in str.upper(tmpheader): # Read metadata ADC1
                   mynumero = re.search(r'\[ADC(\d+)\]', tmpheader) #re.search(r'[ADC(\d+)]', tmpheader) 
                   indexadc = int(mynumero.group(1)) -1
                   dict_metadata.clear() #dict_metadata_arr[indexadc]
                   idx_metadata = 0
                   adc_readed[indexadc] = 1
            
                if indexadc == 0 and "REPORT-FILE from  written" in str(tmpheader): 
                    para = str.split(str(tmpheader), sep='written')
                    dict_metadata_global["timestamp"]= AGLAEfunction.clean_text(para[1])

                if "cmline1=" in str(tmpheader): # Nom detecteur
                    para = str.split(str(tmpheader), sep='=')
                    text_adc_name = AGLAEfunction.clean_text(para[1])
                    text_adc_name= text_adc_name.upper()
                    if text_adc_name in det_aglae:
                        dict_metadata["adc name"]= text_adc_name
                    else:
                        dict_metadata["adc name"]= "det. OFF"
                    

                    
#cmline2= detector:SDD Ketek ,dia:50mm2 ,window:4um Be, S/N:xxxxx, Angle:50° 
#cmline2= detector:pips ,dia:50mm2 ,window:4um Be, S/N:xxxxx, Angle:50° 

                if "DET:" in str.upper(tmpheader): # Info detecteur
                    para = str.split(str(tmpheader), sep='=')
                    para2 = str.split(para[1], sep=',') # 
                    par_det= str.split(para2[0], sep=':')
                    for i, text in enumerate(para2):
                        text = AGLAEfunction.clean_text(text)
                        text2 = str.split(text, sep=':')[1]
                        if "DET:" in str.upper(text):
                            dict_metadata["det. type"] = str.split(text, sep=':')[1]
                        if "AREA:" in str.upper(text):
                            dict_metadata["det. active area"]= str.split(text, sep=':')[1]
                        if "TCK:" in str.upper(text):
                            dict_metadata["det. thickness"] =str.split(text, sep=':')[1]
                        if "WIN:" in str.upper(text):
                            dict_metadata["det. entrance window"] =str.split(text, sep=':')[1]
                        if "ANGLE:"in str.upper(text) :
                            dict_metadata["det. angle"] =str.split(text, sep=':')[1]
                        if  "S/N:" in str.upper(text): 
                            dict_metadata["det. S/N"] =str.split(text, sep=':')[1]
                
                if "FILTER:" in str.upper(tmpheader): 
                    para = str.split(str(tmpheader), sep='=')
                    para2 = str.split(para[1], sep=',')
                    #para = str.split(str(tmpheader), sep=':')
                    #text = AGLAEFile.clean_text(para[1])  #remplace µ par u et supprime \\r\\n
                    for i, text in enumerate(para2):
                        text = AGLAEfunction.clean_text(text)
                        #dict_metadata["filter"] =text
                        if "WIN:" in str.upper(text):
                            dict_metadata["det. entrance window"] =str.split(text, sep=':')[1]
                        if "ANGLE:"in str.upper(text) :
                            dict_metadata["det. angle"] =str.split(text, sep=':')[1]
                        if "FILTER:"in str.upper(text) :
                            dict_metadata["det. filter"] =str.split(text, sep=':')[1]
                        if  "S/N:" in str.upper(text): 
                            dict_metadata["det. S/N"] =str.split(text, sep=':')[1]

                if "CALIBRATION:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])
                    dict_metadata["calibration"] = text

                if "INSTITUTION:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])  #remplace µ par u et supprime \\r\\n
                    dict_metadata_global["institution"] = text

                if "SAMP. INFO:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])
                    dict_metadata_global["analyse description"] = text

                if "REF ANALYSE:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])
                   # if "STANDARD:" in str.upper(text): #if text == "satndar":
                    dict_metadata_global["ref. analyse"] = text
                   # else:
                    #    dict_metadata_global["ref. object"] = text
                        

                if "USERNAME:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])  
                    dict_metadata_global["username"] =text

                if "PRJ EUPHROSYNE:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])  
                    dict_metadata_global["prj euphrosyne"] =text

                if "OBJ EUPHROSYNE:" in str.upper(tmpheader):
                    para = str.split(str(tmpheader), sep=':')
                    text = AGLAEfunction.clean_text(para[1])  
                    dict_metadata_global["obj euphrosyne"] =text
                    if str.upper (text) == "STANDARD":
                        dict_metadata_global["target type"] = "standard"
                    else:
                        dict_metadata_global["target type"] = "object"


                if "MAP SIZE:" in str.upper(tmpheader):
                    para2 = str.split(str(tmpheader), sep=':')
                    para2 = str.split(para2[1], sep=",")
                    map_info = ["map size x (um)","map size y (um)","pixel size x (um)","pixel size y (um)","pen size (um)","dose/column","dose" ]
                    for i, text in enumerate(para2): 
                        text = AGLAEfunction.clean_text(text)
                        para2[i] = text
                        dict_metadata_global[map_info[i]] = text
                        
    #cmline7= calibration: MCA a= 1, MCA b= 1, MCA c= 0
              
                #cmline9= Exp.Info:Proton , 2976 keV        
                if "EXP.INFO" in str.upper(tmpheader): 
                    para2 = str.split(str(tmpheader), sep=':')
                    para2 = str.split(para2[1], sep=",")
                    para2 = para2[0:2]
                    beam_info = ["particle", "beam energy"]

                    for i, text in enumerate(para2): 
                        text = AGLAEfunction.clean_text(text)
                        dict_metadata_global[beam_info[i]] = text
                                     
             
                
                if np.any(adc_readed) == True and end_adc == False:
                    dict_adc_metadata_arr[indexadc] = dict_metadata.copy()
                    
                
                #toto.append(dict_metadata.copy())
                
                fin_header = '[LISTDATA]' in str.upper(tmpheader) or t > 5000
                # header1.append(tmpheader)
        # Info IBIL en constant
        dict_metadata= {}
        dict_metadata["spectro name"] = "IBIL"
        dict_metadata["calibration"] = "MCA a= 0.801, MCA b= 189.0, MCA c= 0"
        dict_metadata["spectro. S/N"]= "unknown"
        dict_metadata["spectro. angle"] = "45"
        dict_metadata["spectro. slit size"] = "100 um"
        dict_metadata["fiber diameter"] = "1000 um"
        dict_metadata["fiber S/N"] = "unknown"
        dict_metadata["spectro. type"] = "QE65000 Ocean Optics"
        dict_adc_metadata_arr[12] = dict_metadata.copy() # GAMMA
        return dict_adc_metadata_arr,dict_metadata_global
    
    def clean_text(text):
        """Nettoie le texte en remplaçant les caractères spéciaux et en supprimant les retours à la ligne."""
        text = text.replace("\\xb5", 'u')
        text = text.replace("\r\n", '')
        text = text.replace('\n', '')
        text = text.replace("\\", 'jj')
        text = text.strip()
                        
        return text
       






   



        
    






    

    
    

    # ------------------------------------------------------------------------------------------------
    # Décodage LST événement par événement (vectorisé NumPy)
    # ------------------------------------------------------------------------------------------------
    # Format d'un événement dans les données binaires (mots de 16 bits, 0xFFFF ignorés) :
    #   [mot ADC : 1 bit par ADC présent] [0x8000] [valeur de l'ADC de plus petit bit] ... [valeur du plus grand bit]
    # La valeur de l'ADC b est à : position(0x8000) + nb de bits actifs du mot ADC parmi les bits 0..b
    # Chaque événement porte ses propres X (COORD_X) et Y (COORD_Y) : pas besoin de chercher les colonnes.

    LST_CHUNK_WORDS = 16_000_000      # mots de 16 bits lus à chaque bloc (32 Mo, nb pair : garde l'alignement 32 bits)
    # Top d'horloge MPAWIN (1 par seconde) : mot de 32 bits [mot bas >= 0xF000][0x4000], aligné sur 32 bits.
    # Leur nombre donne le temps réel d'acquisition (le LST ne contient pas le live time).
    TIMER_WORD = 0x4000
    PASS_SWITCH_MIN_EVENTS = 1000     # nb d'événements de la passe suivante pour valider un changement de passe
    # ADC extractibles -> famille (donne le nb de canaux via [NB_CHANNEL] du .ini).
    # Un ADC est extrait s'il a des événements dans le LST (le OFF du .ini n'est plus utilisé).
    ADC_FAMILY = {0: "pixe", 1: "pixe", 2: "pixe", 3: "pixe", 4: "pixe",   # X1, X2, X3, X4, X0
                  5: "rbs", 6: "rbs", 7: "rbs",                           # RBS, RBS135, RBS150
                  10: "gamma20", 11: "gamma70"}
    _POPCOUNT16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)

    @staticmethod
    def read_lst_data_offset(path_lst):
        """Position (en octets) du début des données binaires, juste après la ligne [LISTDATA]."""
        with open(path_lst, "rb") as f:
            for _ in range(5000):
                line = f.readline()
                if not line:
                    break
                if line.strip().upper() == b"[LISTDATA]":
                    return f.tell()
        raise ValueError(f"[LISTDATA] introuvable dans {path_lst}")

    @staticmethod
    def accumulate_events(d, s, mask, x, y, adc_cube, adc_nch, cube_shape, adc_counts):
        """Ajoute les événements (une seule passe) dans les cubes (Y, X, canaux) de chaque ADC.
        d : données ; s : position des 0x8000 ; mask : mot ADC ; x, y : indices dans le cube (déjà binnés).
        adc_nch : ADC extractibles -> nb de canaux. Le cube d'un ADC est créé à son premier événement.
        adc_counts : nb d'événements par ADC (mis à jour)."""
        if len(mask) == 0:
            return
        popcount = AGLAEfunction._POPCOUNT16
        bits_presents = int(np.bitwise_or.reduce(mask))
        for adc, nch in adc_nch.items():
            if not (bits_presents >> adc) & 1:
                continue
            has = ((mask >> adc) & 1).astype(bool)
            adc_counts[adc] = adc_counts.get(adc, 0) + int(has.sum())
            cube = adc_cube.get(adc)
            if cube is None:
                cube = adc_cube[adc] = np.zeros(cube_shape + (nch,), dtype=np.uint32)
            n_cols = cube.shape[1]
            pos = s[has] + popcount[mask[has] & ((2 << adc) - 1)]
            ch = d[pos].astype(np.int64) & (nch - 1)
            keep = ch != 0  # canal 0 ignoré (comme l'ancien code)
            lin = (y[has][keep] * n_cols + x[has][keep]) * nch + ch[keep]
            flat = cube.reshape(-1)
            np.add(flat, np.bincount(lin, minlength=flat.size), out=flat, casting="unsafe")

    def extract_lst_vector(path_lst:str, dict_para_global:dict,_dict_adc_metadata_arr:dict,bin_x:int,bin_y:int):
        """Lit le LST et écrit les cartes (Y, X, canaux) de chaque ADC dans le HDF5, passe par passe.

        - Les données sont lues par blocs ; le dernier événement d'un bloc (peut-être incomplet) est relu au bloc suivant.
        - Chaque événement est placé dans le pixel donné par ses propres X / Y (sens de balayage indifférent).
        - Evénements rejetés : X ou Y hors carte, Y d'une passe déjà écrite, pics isolés de Y vers une passe future.
        - Changement de passe : quand les événements suivants restent dans une passe supérieure
          (au moins PASS_SWITCH_MIN_EVENTS), la passe courante est écrite dans le HDF5.
        """
        t_start = perf_counter()
        log.info("start reading lst file : %s ", path_lst)
        _dict_channel_adc,_dict_config_mpawin_adc = read_cfg_adc(resource_path("config_lst2hdf5.ini"))
        log.info("adc channel config readed : %s ",_dict_channel_adc)

        # Le .ini ne sert qu'à trouver les ADC des coordonnées ; les détecteurs sont déduits des données
        ADC_X = ADC_Y = None
        for key, value in _dict_config_mpawin_adc.items():
            if str.upper(value) == "COORD_X":
                ADC_X = int(key)
            elif str.upper(value) == "COORD_Y":
                ADC_Y = int(key)
        if ADC_X is None or ADC_Y is None:
            raise ValueError("COORD_X et COORD_Y doivent être définis dans [CFG_MPAWIN]")

        # --- Géométrie de la carto
        sizeX = int(int(dict_para_global['map size x (um)']) / int(dict_para_global['pixel size x (um)']))
        sizeY = int(int(dict_para_global['map size y (um)']) / int(dict_para_global['pixel size y (um)']))
        pensize = int(dict_para_global["pen size (um)"])
        if pensize > 0:
            nb_pass_y = max(1, int(sizeY / (pensize / int(dict_para_global["pixel size y (um)"]))))
        else:
            nb_pass_y = 1
        nb_column = int(sizeY / nb_pass_y)   # nb de lignes Y par passe
        print("map size = ", sizeX, "x", sizeY, " passes:", nb_pass_y, " lignes/passe:", nb_column)
        log.info(" Map size X : %s, Map size Y : %s, passes : %s, lignes/passe : %s", sizeX, sizeY, nb_pass_y, nb_column)

        # --- Cubes d'une passe, directement binnés : (lignes/bin_y, colonnes/bin_x, canaux)
        # Lignes / colonnes en trop si non divisible : ignorées (comme la fonction binning)
        bin_x, bin_y = max(1, int(bin_x)), max(1, int(bin_y))
        rows_bin, cols_bin = nb_column // bin_y, sizeX // bin_x
        if nb_column % bin_y or sizeX % bin_x:
            log.warning("Binning X%s Y%s : %s ligne(s)/passe et %s colonne(s) ignorée(s) (non divisible)",
                        bin_x, bin_y, nb_column % bin_y, sizeX % bin_x)
        nb_canaux = {"pixe": int(_dict_channel_adc['pixe']), "rbs": int(_dict_channel_adc['rbs']),
                     "gamma20": int(_dict_channel_adc['gamma20']), "gamma70": int(_dict_channel_adc['gamma70'])}

        # ADC extractibles (hors coordonnées) -> nb de canaux
        adc_nch = {adc: nb_canaux[famille] for adc, famille in AGLAEfunction.ADC_FAMILY.items()
                   if adc not in (ADC_X, ADC_Y)}
        adc_cube = {}     # ADC -> cube de la passe, créé au premier événement de l'ADC
        adc_counts = {}   # ADC -> nb d'événements
        bits_vus = 0      # tous les bits ADC rencontrés dans le fichier

        detectors_written = set()  # détecteurs déjà écrits (écrits ensuite à chaque passe, même à zéro)
        combined_actifs = []       # sommes combinées retenues (décidé à la 1re passe écrite)
        path_hdf5 = AGLAEfunction.map_hdf5_filename(path_lst, bin_x, bin_y)
        h5out = h5py.File(path_hdf5, 'a')   # ouvert une seule fois pour toute l'extraction

        def write_cubes(num_pass, cubes):
            """Ecrit une passe (cubes + sommes PIXE combinées) dans le HDF5. Exécuté dans le thread d'écriture."""
            def write(detector, data, metadata):
                if detector in detectors_written or data.any():
                    AGLAEfunction.write_map_dataset(h5out, data, detector, num_pass, metadata)
                    detectors_written.add(detector)

            if not detectors_written and not combined_actifs:
                # 1re passe écrite : une somme combinée n'est gardée que si TOUS ses détecteurs ont des données
                actifs = {adc for adc, cube in cubes.items() if cube.any()}
                for num_det, (indices, _) in AGLAEfunction.COMBINED_PIXE.items():
                    if all(i in actifs for i in indices):
                        combined_actifs.append(num_det)
                    else:
                        log.info("Somme %s non écrite : détecteur(s) %s sans données", ret_adc_name(num_det),
                                 [ret_adc_name(i) for i in indices if i not in actifs])

            for adc, cube in cubes.items():
                write(ret_adc_name(adc), cube, _dict_adc_metadata_arr[adc])
            for num_det in combined_actifs:
                indices, idx_meta = AGLAEfunction.COMBINED_PIXE[num_det]
                parts = [cubes[i] for i in indices]
                data = parts[0].copy()
                for part in parts[1:]:
                    data += part
                write(ret_adc_name(num_det), data, _dict_adc_metadata_arr[idx_meta])

        # Thread d'écriture : la compression HDF5 d'une passe se fait pendant le décodage de la suivante.
        # File limitée à 1 passe en attente (mémoire bornée) ; seul ce thread utilise h5out.
        write_queue = queue.Queue(maxsize=1)
        writer_errors = []

        def writer():
            while True:
                item = write_queue.get()
                if item is None:
                    return
                if writer_errors:
                    continue   # après une erreur : on vide la file sans écrire
                try:
                    write_cubes(*item)
                except Exception as e:
                    log.exception("Erreur d'écriture HDF5 (passe %s)", item[0])
                    writer_errors.append(e)

        writer_thread = threading.Thread(target=writer, name="hdf5-writer", daemon=True)

        def write_pass(num_pass):
            """Envoie la passe au thread d'écriture et repart avec des cubes vides."""
            if writer_errors:
                raise writer_errors[0]
            write_queue.put((num_pass, dict(adc_cube)))
            for adc in adc_cube:
                adc_cube[adc] = np.zeros_like(adc_cube[adc])

        # --- Lecture des données
        popcount = AGLAEfunction._POPCOUNT16
        max_x = ret_range_bytes(sizeX - 1)
        max_y = ret_range_bytes(sizeY - 1)
        chunk_words = AGLAEfunction.LST_CHUNK_WORDS
        data_offset = AGLAEfunction.read_lst_data_offset(path_lst)
        size_data = max(1, os.path.getsize(path_lst) - data_offset)

        cur_pass = 0
        nb_read = 0
        n_evt = n_evt_out = n_evt_rejected = 0
        n_ticks = 0       # tops d'horloge (secondes)
        carry = np.empty(0, dtype=np.uint16)
        print(f"1 // {nb_pass_y}")

        with h5out, open(path_lst, "rb") as file_lst:   # h5out fermé à la fin, même en cas d'erreur
            writer_thread.start()
            try:
                file_lst.seek(data_offset)
                fin = False
                while not fin and cur_pass < nb_pass_y:
                    raw = np.fromfile(file_lst, dtype=np.uint16, count=chunk_words)
                    nb_read += 2 * len(raw)
                    fin = len(raw) < chunk_words
                    pairs = raw[:len(raw) // 2 * 2]   # bloc pair -> mots bas aux index pairs, hauts aux impairs
                    n_ticks += int(np.count_nonzero((pairs[1::2] == AGLAEfunction.TIMER_WORD) & (pairs[0::2] >= 0xF000)))
                    d = np.concatenate((carry, raw[raw != 0xFFFF]))
                    carry = np.empty(0, dtype=np.uint16)

                    # Repère les événements : mot ADC juste avant chaque 0x8000
                    s = np.flatnonzero(d == 0x8000)
                    s = s[s > 0]
                    if not fin and len(s):
                        carry = d[s[-1] - 1:]   # dernier événement peut-être incomplet -> relu au bloc suivant
                        s = s[:-1]
                    mask = d[s - 1].astype(np.int64)
                    complete = s + popcount[mask] < len(d)
                    has_xy = ((mask >> ADC_X) & 1).astype(bool) & ((mask >> ADC_Y) & 1).astype(bool)
                    s, mask = s[complete & has_xy], mask[complete & has_xy]
                    if len(mask):
                        bits_vus |= int(np.bitwise_or.reduce(mask))

                    # Coordonnées de chaque événement
                    x = d[s + popcount[mask & ((2 << ADC_X) - 1)]].astype(np.int64) & max_x
                    y = d[s + popcount[mask & ((2 << ADC_Y) - 1)]].astype(np.int64) & max_y
                    in_map = (x < sizeX) & (y < nb_pass_y * nb_column)
                    n_evt += len(s)
                    n_evt_out += int((~in_map).sum())
                    s, mask, x, y = s[in_map], mask[in_map], x[in_map], y[in_map]
                    p = y // nb_column   # passe de chaque événement

                    # Découpe le bloc par passe (les événements sont dans l'ordre du balayage)
                    i0 = 0
                    while True:
                        pe = p[i0:]
                        # Point de changement de passe T : sépare au mieux "passe courante avant T" et
                        # "passe supérieure à partir de T". Un événement isolé (Y aberrant ou en retard),
                        # d'un côté comme de l'autre, ne déplace pas T.
                        is_cur = pe == cur_pass
                        is_ahead = pe > cur_pass
                        n_ahead = int(is_ahead.sum())
                        if n_ahead == 0:
                            T = len(pe)
                        else:
                            c_cur = np.concatenate(([0], np.cumsum(is_cur)))       # nb passe courante avant T
                            c_ahead = np.concatenate(([0], np.cumsum(is_ahead)))   # nb passe supérieure avant T
                            T = int(np.argmax(c_cur + (n_ahead - c_ahead)))

                        seg = slice(i0, i0 + T)
                        in_pass = p[seg] == cur_pass
                        n_evt_rejected += int((~in_pass).sum())
                        # Coordonnées binnées dans la passe ; hors cube = lignes/colonnes ignorées par le binning
                        xb = x[seg][in_pass] // bin_x
                        yb = (y[seg][in_pass] - cur_pass * nb_column) // bin_y
                        in_cube = (xb < cols_bin) & (yb < rows_bin)
                        AGLAEfunction.accumulate_events(d, s[seg][in_pass][in_cube], mask[seg][in_pass][in_cube],
                                                        xb[in_cube], yb[in_cube], adc_cube, adc_nch,
                                                        (rows_bin, cols_bin), adc_counts)
                        if T == len(pe):
                            break
                        if len(pe) - T < AGLAEfunction.PASS_SWITCH_MIN_EVENTS and not fin:
                            carry = d[s[i0 + T] - 1:]   # changement de passe pas encore confirmé : relu au bloc suivant
                            break
                        # Nouvelle passe = passe la plus fréquente juste après T
                        p_next = pe[T:T + 2000]
                        p_next = p_next[p_next > cur_pass]
                        if len(p_next) == 0:   # ne restent que des événements de passes déjà écrites
                            n_evt_rejected += len(pe) - T
                            break
                        new_pass = int(np.bincount(p_next).argmax())

                        progress = int(nb_read / size_data * 100)
                        print(f"progress: {progress} %")
                        log.info("Line %s / %s written, progress: %s%%", cur_pass, nb_pass_y - 1, progress)
                        write_pass(cur_pass)
                        for q in range(cur_pass + 1, new_pass):
                            log.warning("Passe %s sans événement : écrite à zéro", q)
                            write_pass(q)
                        cur_pass = new_pass
                        print(f"{cur_pass + 1} // {nb_pass_y}")
                        i0 += T

                if fin:
                    print("\n End LST file found")
                    log.info("End LST file found at read total : %s / %s ", nb_read, size_data)
                if cur_pass < nb_pass_y:
                    write_pass(cur_pass)   # dernière passe (éventuellement incomplète si l'acquisition a été arrêtée)
                    log.info("Line %s / %s written (last)", cur_pass, nb_pass_y - 1)
            finally:
                write_queue.put(None)   # fin du thread d'écriture (après les passes en attente)
                writer_thread.join()
        if writer_errors:
            raise writer_errors[0]

        # Bilan des détecteurs trouvés dans les données
        detectes = ", ".join(f"{ret_adc_name(adc)} (ADC {adc}) : {adc_counts[adc]}" for adc in sorted(adc_counts))
        print("Détecteurs avec données :", detectes)
        log.info("Détecteurs avec données : %s", detectes)
        for bit in range(16):
            if (bits_vus >> bit) & 1 and bit not in (ADC_X, ADC_Y) and bit not in adc_nch:
                log.warning("ADC %s : événements présents mais non extrait (ADC ignoré ou non géré)", bit)
                print(f"ATTENTION : ADC {bit} a des événements mais n'est pas extrait")

        # Temps réel d'acquisition = nb de tops d'horloge ; écrit dans les attributs globaux par write_hdf5_metadata
        dict_para_global["acquisition time (sec.)"] = n_ticks
        log.info("Temps d'acquisition (tops d'horloge du LST) : %s s", n_ticks)
        msg = (f"Evénements : {n_evt} | hors carte : {n_evt_out} | rejetés (Y hors passe) : {n_evt_rejected} | "
               f"temps d'acquisition : {n_ticks} s | "
               f"passes écrites : {min(cur_pass + 1, nb_pass_y)} / {nb_pass_y} | {perf_counter() - t_start:.1f} s")
        print(msg)
        log.info(msg)



    def ascii_to_hdf5(path_ascii:str, dict_metadata_global:dict,  dict_adc_metadata_arr:np):
        """Fonction pour lire les fichiers ascii spectra et les mettre dans un fichier HDF5"""
        head_tail = os.path.split(path_ascii)# Split le Path et le fichier
        datainname = head_tail[1].split("_")
        sum_all_x = [0,0,0,0,0]
        _dict_config_mpawin_adc,_list_ext_ascii,_list_ext_ascii_cmb = read_cfg_adc_ascii(resource_path("config_lst2hdf5.ini"))
        print(_list_ext_ascii,_list_ext_ascii_cmb)

        if len(datainname) > 4:
            _dateacq = datainname[0]
            _num_analyse = datainname[1]
            _objetacq = datainname[2]
            _projetacq = datainname[3]
        else:
            _dateacq = "?"
            _objetacq = "?"
            _projetacq = "?"
    
        type_hdf5 = dict_metadata_global["target type"] # OBJ ou STD
        hdf5_group = _dateacq + "_" + _num_analyse + "_" + dict_metadata_global["ref. analyse"] #_type_hdf5
        list_spectra_aglae , file_x0 = list_spectra_with_same_name(path_ascii,_list_ext_ascii+_list_ext_ascii_cmb) #" Liste des fichiers spectra .X0, .x1, .x2, .x3, .x4, ...."

        if file_x0 != None: 
            gupix_acq_time, real_dose = gupix_metadata_acq_time_and_dose(os.path.join(head_tail[0],file_x0[0])) #"""Récupère les métadonnées du fichier GUPIX"""
        else:
            gupix_acq_time = 0
            real_dose = 0

        dict_metadata_global["acquisition time (sec.)"] = gupix_acq_time
        dict_metadata_global["dose"] = real_dose
        dict_metadata_global.update(dict_metadata_global) # Met à jour les métadonnées globales avec les métadonnées GUPIX
            

        print(type_hdf5)
        #hdf5_file_obj = os.path.join(head_tail[0],dateacq + "_" +projetacq + "_" + 'type_hdf5' + ".hdf5")
        hdf5_file_obj = os.path.join(head_tail[0],_dateacq + "_" + _projetacq + "_" + "batch_IBA" + ".hdf5")
        hdf5_file_std = os.path.join(head_tail[0],_dateacq + "_" + _projetacq + "_" + "standard_IBA" + ".hdf5")


        if str.upper(type_hdf5) == 'STANDARD' or str.upper(type_hdf5) == 'STD': # OBJ + STD
            AGLAEfunction.create_empty_prj_hdf5(hdf5_file_std,hdf5_group)
            AGLAEfunction.metadata_prj_hdf5(hdf5_file_std,hdf5_group,dict_glob_metadata=dict_metadata_global)
            list_hdf5 = [hdf5_file_std]
        else: # only OBJ
            hdf5_file_std = "none" 
            #AGLAEFile.create_empty_prj_hdf5(hdf5_file_obj,hdf5_group,dict_glob_metadata=dict_metadata_global)
            AGLAEfunction.create_empty_prj_hdf5(hdf5_file_obj,hdf5_group)
            AGLAEfunction.metadata_prj_hdf5(hdf5_file_obj,hdf5_group,dict_glob_metadata=dict_metadata_global) 
            list_hdf5 = [hdf5_file_obj]

        metadata_one_adc = dict_adc_metadata_arr[0]
        list_ext = ["X1", "X2", "X3", "X4", "X0", "R8", "R135", "R150", "Coord_X", "Coord_Y", "G20", "G70","IL0"]
      
        list_ext_combined = ["X10", "X11", "X12", "X13", "X14", "X1234", "X34", "X23"]
        
        for spe in list_spectra_aglae: # list des fichiers ascii spectra .X0, .x1, .x2, .x3, .x4, ....
            _path_spe=os.path.join(head_tail[0],spe)
            str_ext_spe = str.upper(spe.split(".")[1]) #'Recupère extension du fichier'       
            
            try:    
                adc_indx= list_ext.index(str_ext_spe)
            except:
                adc_indx = -1
                #print("Not found in list_ext")
                        
            if str_ext_spe in _list_ext_ascii_cmb: # Si trouvé dans la liste des spectres combined X'
                try:
                    metadata_one_adc={}
                    G_header = dict_gupix_metadata["gupix header"]
                    metadata_one_adc = build_metadata_combined(str_ext_spe,sum_all_x,G_header)
                                                
                except:
                    metadata_one_adc["Det. type"] = 'Extension not found'
                                            
            else:
               
                if 'X' in str_ext_spe or 'x' in str_ext_spe: # Spectres PIXE
                    metadata_one_adc = dict_adc_metadata_arr[adc_indx]
                    dict_gupix_metadata = gupix_metadata_from_path(_path_spe)
                    metadata_one_adc.update(dict_gupix_metadata)
                    sum_all_x[adc_indx] = int(metadata_one_adc["spectra sum"])
                else:
                    metadata_one_adc = {}
                    metadata_one_adc = dict_adc_metadata_arr[adc_indx]
                    
            try:
                np_data_spectre = read_ascii_spectra(_path_spe,dict_metadata_global)
            except:
                np_data_spectre = read_ascii_spectra_2column(_path_spe)

            for local_hdf5_file in list_hdf5:
                AGLAEfunction.feed_existing_hdf5(filename= local_hdf5_file, data= np_data_spectre, group_name= hdf5_group, dataset_name= str_ext_spe, metadata_one_adc= metadata_one_adc) 

    def copy_hdf5_to_folder(hdf5_file, path_ascii):
        """Copie un fichier HDF5 vers un dossier de destination."""
        head_tail = os.path.split(path_ascii)  # Split le Path et le fichier
        dest_folder = os.path.join(head_tail[0], "HDF5_maps_files")  
        dest_file = dest_folder + os.sep + os.path.basename(hdf5_file)  # Nom du fichier HDF5 sans le chemin

        if not os.path.exists(dest_folder):
            os.makedirs(dest_folder)
        shutil.copy(hdf5_file, dest_file)







   

@staticmethod
def get_indx_sum(str_ext_spe):
    """Retourne les indices à utiliser pour la somme des spectres combinés."""
    # Définition des variables représentant les indices à sélectionner
    switcher = {
                "X10":  [0, 1, 2, 3], #2A
                'X1234' : [0, 1, 2, 3],
                'X34' : [2, 3],
                'X23' : [1, 2],
                'X12' : [2, 3],
                'X13' : [0, 2],
                "X11":  [0, 1], #2A
                "X14":  [0, 3], #2A
                "X123": [0, 1, 2], #2A
                "X134": [0, 2, 3], #2A
                }
    return switcher.get(str_ext_spe)

@staticmethod
def sum_by_indices(arr, indices):
    """Somme les éléments d'un tableau selon les indices spécifiés."""
    sum1 =  sum(arr[i] for i in indices)
    return sum1

@staticmethod
def build_metadata_combined(str_ext_spe, sum_all_x,G_header):
    """Construit les métadonnées combinées à partir des données fournies."""
    metadata_one_adc = {}
    #indx_combined = list_ext_combined.index(str_ext_spe)
    indx_to_sum = get_indx_sum(str_ext_spe)
    sum_x2 = sum_by_indices(sum_all_x, indx_to_sum)

    # Remplace avec la bonne sum
    parts = G_header.split(' ')
    parts[4] = str(sum_x2)
    new_header = ' '.join(parts)
    metadata_one_adc["spectra sum"] = str(sum_x2)
    metadata_one_adc["gupix header"] = new_header
    metadata_one_adc["Det. type"] = "SDD Ketek"
    indices_str = " + ".join(f"X{i+1}" for i in indx_to_sum)
    metadata_one_adc["Combination of "] = f"detector {indices_str}" #str_ext_spe
    metadata_one_adc["Det. filter"] = "See Combination of"
    metadata_one_adc["Det. thickness"] = "See Combination of"

    return metadata_one_adc

@staticmethod
def ret_adc_name(num_adc):
   """"""
   switcher = {
               0: "X1",
               1: "X2",
               2: "X3",
               3: "X4",
               4: "X0",  # 2A
               5: "RBS",
               6: "RBS135",
               7: "RBS150",
               8: "Coord_X",
               9: "Coord_Y",
               10: "GAMMA20",
               11: "GAMMA70",
               12: "X12",
               13: "X13",
               14: "X14",
               23: "X23",
               134:"X134",
               34: "X34",
                            }
   return switcher.get(num_adc)



@staticmethod
def ret_range_bytes(val):
    """Donne n°bits max pour valeur"""
    for bits in range(16):
        if val & (0b0000000000000001 << bits):
            nombre_bytes = bits
    return  2**(nombre_bytes+1) - 1

@staticmethod    
def resource_path(relative_path):
    """Obtenir le chemin absolu vers une ressource, fonctionne pour dev et build PyInstaller"""
    # try:
    #     base_path = sys._MEIPASS
    # except AttributeError:
    #     base_path = os.path.abspath(".")

    base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

@staticmethod    
def read_cfg_adc(path=None):
    """Lit config_lst2hdf5.ini.
    Renvoie (nb de canaux par famille, config MPAWIN {n° ADC: nom}).
    Pour les cartes, seuls [NB_CHANNEL] et les ADC COORD_X / COORD_Y de [CFG_MPAWIN] sont utilisés :
    les détecteurs extraits sont déduits des données du LST, les sommes combinées sont dans
    AGLAEfunction.COMBINED_PIXE.
    Une section absente est remplacée par les valeurs par défaut (avec un avertissement)."""
    defaults = {
        'NB_CHANNEL': {"pixe": "2048", "rbs": "512", "gamma20": "2048", "gamma70": "2048"},
        'CFG_MPAWIN': {"0": "X1", "1": "X2", "2": "X3", "3": "X4", "4": "X0", "5": "OFF", "6": "RBS135",
                       "7": "RBS150", "8": "Coord_X", "9": "Coord_Y", "10": "GAMMA20", "11": "GAMMA70"},
    }
    if not path: path = 'config_lst2hdf5.ini'
    config = configparser.ConfigParser()
    if not config.read(resource_path(path), encoding="utf-8"):
        log.warning("Fichier de configuration %s introuvable : valeurs par défaut utilisées", path)

    sections = {}
    for section_name, default in defaults.items():
        if config.has_section(section_name):
            sections[section_name] = dict(default, **dict(config[section_name].items()))
        else:
            log.warning("Section [%s] absente de %s : valeurs par défaut %s", section_name, path, default)
            sections[section_name] = dict(default)
    for section_name, values in sections.items():
        print(f"[{section_name}] {values}")

    dict_channel_adc = sections['NB_CHANNEL']
    dict_config_mpawin_adc = sections['CFG_MPAWIN']
    return dict_channel_adc, dict_config_mpawin_adc

@staticmethod    
def read_cfg_adc_ascii(path=None):
        if not path: path = 'config_lst2hdf5.ini'
        config = configparser.ConfigParser()
        config.read(path, encoding="utf-8")
        config.sections()
        list_ext_ascii =[]
        list_ext_ascii_cmb =[]
        dict_config_mpawin_adc = {}       
        print("Reading configuration from:", path)

        # Lecture des valeurs de la section MPAWIN
        section_name = 'CFG_MPAWIN'
        for key, value in config[section_name].items():
            print(f"{key}: {value}")
            dict_config_mpawin_adc[key] = value

        section_name = 'LST_EXT_ASCII'
        elements_str = config.get(section_name, 'EXT', fallback='')
        list_ext_ascii = [e.strip() for e in elements_str.split(',') if e.strip()]

        list_ext_ascii_cmb = config.get(section_name, 'EXT_COMBINED', fallback='')
        list_ext_ascii_cmb = [e.strip() for e in list_ext_ascii_cmb.split(',') if e.strip()]
        

        return dict_config_mpawin_adc,list_ext_ascii,list_ext_ascii_cmb



@staticmethod
def images_to_hdf5(path_ascii:str, dict_metadata_global:dict):
    '''Fonction pour lire les images du dossier Screen_capture et les mettre dans un fichier HDF5'''
    head_tail = os.path.split(path_ascii)# Split le Path et le fichier
    datainname = head_tail[1].split("_")

    if len(datainname) > 4:
        _dateacq = datainname[0]     #En général la date acquisition -> 20250105''
        _num_analyse = datainname[1] # Numéro de l'analyse
        _objetacq = datainname[2]    # Objet de l'acquisition
        _projetacq = datainname[3]   # Projet de l'acquisition
    else:
        _dateacq = "?"
        _objetacq = "?"
        _projetacq = "?"
    # dateacq =  dict_metadata_global["dateacq"] #En général la date acquisition -> 20250105''
    # num_analyse = dict_metadata_global["num analyse"]
    # projetacq = dict_metadata_global["prj"]

    _type_hdf5 =dict_metadata_global["target type"] # object ou standard

    _hdf5_group = _dateacq + "_" + _num_analyse + "_" + dict_metadata_global["ref. analyse"] #_type_hdf5
    _path_image_dir = os.path.join(head_tail[0], 'Screen_capture')
    path_image = os.path.join(_path_image_dir,_dateacq + "_" + _num_analyse)
    try: 
        list_image, image_video = get_images_by_base_name(path_image)
    except:
        list_image = []
        image_video = []
        print("No images found in Screen_capture folder")
        return  
    
    list_hdf5 = []
    hdf5_file_obj = os.path.join(head_tail[0],_dateacq + "_" +_projetacq + "_" + "batch_IBA" + ".hdf5")
    hdf5_file_std = os.path.join(head_tail[0],_dateacq + "_" +_projetacq + "_" + "standard_IBA" + ".hdf5")

    if str.upper(_type_hdf5) == 'STD' or str.upper(_type_hdf5) == 'STANDARD': # OBJ + STD   
        list_hdf5 = [hdf5_file_std]
        hdf5_file_obj = "none"
    else:
        list_hdf5 = [hdf5_file_obj]
        hdf5_file_std = "none"   

    for local_hdf5_file in list_hdf5:
        if  list_image != []:
            AGLAEfunction.feed_image_hdf5(filename=local_hdf5_file, image_path=list_image, 
                                    path_image_dir= _path_image_dir,group_name=_hdf5_group)   
        if image_video != []:
           img_name = _dateacq + "_" + _num_analyse + "_" + "image_area"
           AGLAEfunction.feed_image_video_hdf5(img_name=img_name,filename=local_hdf5_file, path_image_video=image_video, 
                                           path_image_dir= _path_image_dir, group_name=_hdf5_group)

 


                        
        # if type_hdf5 == "STD":

        #     AGLAEFile.feed_existing_hdf5(filename= hdf5_file_std, data= np_data_spectre, group_name=hdf5_group, dataset_name = hdf5_dataset)
        # else:
        #     AGLAEFile.feed_existing_hdf5(filename= hdf5_file_obj, data= np_data_spectre, group_name=hdf5_group, dataset_name = hdf5_dataset)
def search_Dose(header:str):
    """Search for the dose in the header string"""
   # str = "2025 06 55252 741 6065686  'KNHLNorth-1-02,1000,1000,50,50,500,40,2000000,Proton , 2999 keV , 40mm He , 50 um Al , OFF , 50 um Al + 20 um Cr , OFF'"
    par1 = header.split("'")
    par2 = par1[1].split(',')
    if len(par2) > 6:   
        dose = par2[7]  # Dose is the 7th element in the list
        dose = dose.strip()  # Remove any leading or trailing whitespace
    else:
        dose = "0"
    return dose

     
def read_ascii_spectra(path_ascii:str, dict_metadata_global:dict=None):
    """Read spectra format GUPIX -> 1 Column"""
    with open(path_ascii) as File_Spectre:
        header1 = File_Spectre.readline()
        header1 = File_Spectre.readline()
        data_spectre = File_Spectre.readlines()
        data_spectre = np.array(data_spectre)
        data_spectre = data_spectre.astype(np.int32)               
    return data_spectre

def read_ascii_spectra_2column(path_ascii:str):
    """Read spectra format SimNRA (RBS) -> 2 Column"""

    with open(path_ascii) as File_Spectre:
        header1 = File_Spectre.readline()
        as_header = False
        if header1 == "[DISPLAY]\n":
            as_header = True
            str = ""
            while str !="[DATA]\n":
                str = File_Spectre.readline()
                if str =="[DATA]\n":
                    break
                                
        data_spectre = File_Spectre.readlines()
        if as_header== False:
            data_spectre.insert(0,header1) 
        np_data_spectre = np.empty(len(data_spectre),dtype= np.int32)
        t= [line.split('\t') for line in data_spectre]
        for line,values in t:
            np_data_spectre[np.int32(line)]= np.int32(values)
    
    return np_data_spectre





def get_images_by_base_name(path_image):
    """Retourne les fichiers screen_capture  et capture video correspondant à un nom de base (ex:"20250225_0001*")"""
    head_tail = os.path.split(path_image)# Split le Path et le fichier
    destfile = head_tail[1].split(".")
    # Utilisez glob pour trouver les fichiers correspondants
    try:    
        fichiers = os.listdir(head_tail[0])
    except:
        print("No such file or directory")
        return  None
        
    # Filtre les fichiers avec le motif "toto.*"
    fichiers_image = fnmatch.filter(fichiers, destfile[0] +'*.png')
    fichiers_image_video = fnmatch.filter(fichiers, destfile[0] +'*Video.jpg')
    
    
    return fichiers_image,fichiers_image_video

def list_spectra_with_same_name(path_ascii, list_ext_ascii = ['X1', 'X3', 'X4', 'X11','X23', 'X134', 'X34', 'X13', 'X10','X1234']):
    """Liste les fichiers spectres avec le même nom que le fichier ASCII"""
    head_tail = os.path.split(path_ascii)# Split le Path et le fichier
    destfile = head_tail[1].split(".")
    fichiers = os.listdir(head_tail[0])
    # Filtre les fichiers avec le motif "destfile"
    file_X0 = fnmatch.filter(fichiers, destfile[0] +'.X0')
    fichiers_spectra = fnmatch.filter(fichiers, destfile[0] +'.X0')
    for i,ext in enumerate(list_ext_ascii):
        if i==0:
            fichiers_spectra = fnmatch.filter(fichiers, destfile[0] +'.' + ext)
        else:
            fichiers_spectra += fnmatch.filter(fichiers, destfile[0] +'.' + ext)
        if ext == "X0":
            file_X0 = fnmatch.filter(fichiers, destfile[0] +'.X0')
    
    if len(file_X0) == 0: # Si pas de fichier X0 trouvé improbable mais on vérifie
        file_X0 = fichiers_spectra[0] if fichiers_spectra else None
    print(f"Found spectra files: {fichiers_spectra}")
    # fichiers_spectra += fnmatch.filter(fichiers, destfile[0] +'.R*')
    # fichiers_spectra += fnmatch.filter(fichiers, destfile[0] +'.G*')
    # fichiers_spectra += fnmatch.filter(fichiers, destfile[0] +'.IL*')
  
    return fichiers_spectra , file_X0

def gupix_metadata_from_path(path_ascii):
    """Récupère les métadonnées du fichier GUPIX à partir du chemin du fichier ASCII"""
    dict_metadata = {}
    with open(path_ascii) as f:
       header1 = f.readline()
       header1 = f.readline()
       gupix_hearder= header1.split("'")
       dict_metadata["gupix header"] = gupix_hearder[0] 
       gupix_hearder2= header1.split(" ")
       dict_metadata["spectra sum"] = gupix_hearder2[4]

    return dict_metadata

def gupix_metadata_acq_time_and_dose(path_ascii):
    """Récupère le temps d'acquisition du fichier GUPIX"""
    acq_time = "0"
    with open(path_ascii) as f:
       header1 = f.readline()
       header1 = f.readline()
       gupix_hearder= header1.split("'")
       gupix_hearder2= header1.split(" ")
       acq_time = gupix_hearder2[3]
       try:
        real_dose= search_Dose(header1)
        real_dose = real_dose.replace("'", "")
       except:
        real_dose = "0" # Default dose if not found in header"

    return acq_time,real_dose





def main(self=None):
    print("hello master")
    
    _path_lst = ""
    _fnct = "maps"
    _path_ascii = ""
    _ibil = "" 

    if len(sys.argv) < 2:
        print("Usage:  <arg1:Path of LST file> <arg2: type of extraction 'maps' or 'spectra'> <arg3:path of one ASCII spectra>")
        #_path_lst = "C:\\Data\\2025\\Yvan_IBIL\\lst\\20250630_0029_OBJ_SRV-VISHNU_IBA.lst"
        #_path_lst = "D:\\00_Data-2026\\Tipy\\20250303_0069_OBJ_TIPY_IBA.lst"
        _path_lst = "C:\\Data\\2026\\20260414_DeTuCo\\20260414_0008_OBJ_DETUCO_IBA.lst"
        _bin_x = 2
        _bin_y = 2
        #_path_lst =  "D:\\00_Data-2026\\marbre\\20260316_0011_A0-6-1MC_DEEPEN-DAP_IBA.lst"
        #_path_lst ="C:\\Data\\2025\\Yvan_IBIL\\lst\\20250630_0025_OBJ_SRV-VISHNU_IBA.lst"
        #_path_lst = "C:\\Data\\2026\\aa\\lst\\20260130_0006_STD_SRV_IBA.lst"
       # _path_lst = "C:\\Data\\2024\\test_hdf5_2024\\20240115_0001_STD_SIBILLA_IBA.lst"
        _path_ascii = "NULL"
        # _path_ascii = "C:\\Data\\2025\\Yvan_IBIL\\20250630_SRV-Vishnu\\20250630_0001_STD_SRV-VISHNU_IBA.x0"
        # _path_ascii = "C:\\Data\\2026\\Tranchant\\ascii\\20260302_0020_OBJ_PEAARL_IBA.x0"
        _fnct = "MAPS"
        #_fnct = "SPECTRA"
    elif len(sys.argv) < 3:
        print("Usage:  <arg1: type of extraction 'maps' or 'spectra'> <arg2: Path of LST file> [<arg3: path of one ASCII spectra>]")
        return
    else:
        _fnct = str.upper(lst_arg[1])
        _path_lst = lst_arg[2]
        _bin_x = 1
        _bin_y = 1


        # arg3 (chemin d'un spectre ASCII) optionnel en MAPS : sert à trouver IBIL et le dossier de copie
        _path_ascii = lst_arg[3] if len(lst_arg) > 3 else "NULL"
        if _fnct == "SPECTRA" and _path_ascii == "NULL":
            print("SPECTRA requires <arg3: path of one ASCII spectra>")
            return

        #return
    #_fnct =str.upper("spectra")
    if _fnct not in ["MAPS", "SPECTRA"]:
        print("Function must be 'MAPS' or 'SPECTRA'")
        return
   
    head_tail = os.path.split(_path_lst) # Split le Path et le fichier
    #_path_metafile = os.path.join(head_tail[0], head_tail[1].split(".")[0] + ".metafile") # Chemin du fichier de métadonnées
    #dict_adc_metadata_arr,dict_metadata_global = read_ascii_metadata(_path_metafile) # Lecture des métadonnées du fichier ASCII spectra
    dict_adc_metadata_arr,dict_metadata_global = AGLAEfunction.open_header_lst(_path_lst)
    # metadata_array_to_csv(dict_adc_metadata_arr, _path_lst.replace(".lst", "_metadata_array.csv"))
    # metadata_to_csv(dict_metadata_global, _path_lst.replace(".lst", "_metadata_global.csv"))
    
    # Chemin du fichier HDF5 des cartes (avec suffixe _Xn_Yn si binning)
    path_hdf5 = AGLAEfunction.map_hdf5_filename(_path_lst, _bin_x, _bin_y)

    for arg in sys.argv[1:]:
        print(f"Argument: {arg}")

    if _fnct== "MAPS":
        #_config_adc = read_cfg_adc()
        AGLAEfunction.extract_lst_vector(_path_lst, dict_metadata_global, dict_adc_metadata_arr, bin_x=_bin_x, bin_y=_bin_y)
        AGLAEfunction.write_hdf5_metadata(_path_lst, dict_metadata_global, bin_x=_bin_x, bin_y=_bin_y)
        ibil = False
        if _path_ascii != "NULL":
            ibil,path_edf = AGLAEfunction.search_ibil_folder(_path_ascii)
            if ibil == True:
                AGLAEfunction.ibil_To_hdf5(path_edf,"IBIL",_path_lst,dict_adc_metadata_arr, bin_x=_bin_x, bin_y=_bin_y)

            try:
                AGLAEfunction.copy_hdf5_to_folder(path_hdf5,_path_ascii)
            except Exception as e:
                print(f"Error occurred while copying HDF5 file: {e}")
        else:
            print("No ASCII path given: HDF5 file not copied to HDF5_maps_files")
            log.info("No ASCII path given: HDF5 not copied (%s)", path_hdf5)
    elif _fnct == "SPECTRA":
        AGLAEfunction.ascii_to_hdf5(_path_ascii,dict_metadata_global,dict_adc_metadata_arr)
        images_to_hdf5(_path_ascii,dict_metadata_global)

if __name__ == "__main__":
   lst_arg = sys.argv
   main()
