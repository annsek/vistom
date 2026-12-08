#!/usr/bin/env python3
import argparse, pathlib, ciftools.serialization, mrcfile, sys, numpy, scipy.spatial.transform, json, molviewspec.nodes, os, prody, starfile, volsegtools, shutil


def main():
    """
    Main function to process particle data from *.star file and create
    visualisation files for Mol* Viewer. Parses and validates the command line
    arguments (for the purposes of the code logic). Optionally saves
    transformation matrices to a *.json file.
    """
    args = parseArgs()
    state = StateBuilder(args)
    if args.tomogram_path:
        tomogram_type = getType(args.tomogram_path)
        if tomogram_type == 'bcif':
            tomogram = open(args.tomogram_path, 'rb')
            tomogram_info = (ciftools.serialization.loads(tomogram.read())
                                 ['EM']['volume_data_3d_info'])
            tomogram.close()
            ## numpy.array is easier to work with than plain tuple:
            tomogram_cell_dimensions = numpy.array([
                tomogram_info['spacegroup_cell_size[0]'][0],
                tomogram_info['spacegroup_cell_size[1]'][0],
                tomogram_info['spacegroup_cell_size[2]'][0]])
            origin = numpy.array([
                tomogram_info['origin[0]'][0],
                tomogram_info['origin[1]'][0],
                tomogram_info['origin[2]'][0]])
        elif tomogram_type == 'map':
            tomogram = mrcfile.open(args.tomogram_path)
            ## cella is a peculiar numpy.rec.recarray type:
            tomogram_cell_dimensions = numpy.array(
                tomogram.header.cella.tolist())
            origin = numpy.array(tomogram.header.origin.tolist())
            tomogram.close()
        state.buildTomogram()
    else:
        tomogram_cell_dimensions = None
        origin = None
    is_structure = True if args.structure_path else False
    ## whether just one star and subtomogram average file pair is uploaded:
    single = False if args.star_and_subtomogram else True
    averages = ([args.subtomogram_path] if single
                else args.star_and_subtomogram.values())
    stars = [args.star_path] if single else args.star_and_subtomogram.keys()
    if args.structure_path:
        state.buildStructure()
    all_matrices = []
    assets = {}
    for average, star in zip(averages, stars):
        average = average if args.skip_downsampling else downsample(average)
        state.buildSubtomogram(average)
        subtomogram_type = getType(average)
        if subtomogram_type == 'bcif':
            subtomogram = open(average, 'rb')
            decoded = ciftools.serialization.loads(subtomogram.read())
            ## EM = pack, VOLUME = volsegtools and densityServer
            subtomogram_info = ((decoded['EM'] or decoded['VOLUME'])
                                ['volume_data_3d_info'])
            subtomogram.close()
            subtomogram_cell_dimensions = (
                subtomogram_info['spacegroup_cell_size[0]'][0],
                subtomogram_info['spacegroup_cell_size[1]'][0],
                subtomogram_info['spacegroup_cell_size[2]'][0])
        elif subtomogram_type == 'map':
            subtomogram = mrcfile.open(average)
            subtomogram_cell_dimensions = subtomogram.header.cella.tolist()
            subtomogram.close()
        particles_data = getParticlesData(
            star, args.tomo_name, args.micrograph_name)
        star_pixel_size = getPixelSize(star) if args.scaling else 1
        matrices = computeTransformationMatrices(
            particles_data, tomogram_cell_dimensions, origin, star_pixel_size)
        state.transform(subtomogram_cell_dimensions, is_structure, matrices)
        all_matrices.append(matrices.tolist())
        assets[average.name] = average
    if args.tomogram_path:
        assets[args.tomogram_path.name] = args.tomogram_path
    if args.structure_path:
        assets[args.structure_path.name] = args.structure_path
    (molviewspec.nodes.MVSX(data=state.builder.get_state(), assets=assets)
                           .dump(args.output_path.with_suffix('.mvsx')))
    if args.save_matrices:
        matrices_file = open(
            args.output_path.parent/'transformation_matrices.json', 'w')
        json.dump(all_matrices, matrices_file)
        matrices_file.close()

def parseArgs():
    """
    Parses command line arguments to use further in this script. Validates the
    paths and the arguments, in terms of correct formatting and values, mutual
    exclusivity or redundancy.
    :return: Arguments parsed by argparse.
    :rtype: argparse.Namespace
    """
    ## FileType() opens a file, so .close() is necessary; FileType()().close()
    ## returns None - "or pathlib.Path(path)" ensures returning the correct
    ## type:
    verified_file = (lambda must_exist=True: lambda path:
                    (argparse.FileType('r' if must_exist else 'a')(path).close()
                        or pathlib.Path(path)))
    parser = argparse.ArgumentParser(
        description='''this script reads particle coordinates and orientations,
            a subtomogram average, a reconstructed tomogram, and a structure,
            to create a *.mvsx file for visualisation in Mol* Viewer''',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--star_path', '-s',
        type=verified_file(),
        help='''path to a *.star file with particle coordinates and orientations
            in the tomogram space (Relion format); may contain multiple data
            blocks, but must have at least a "particles" or "images" data block;
            if there is just one data block, it is assumed to contain particle
            data''')
    parser.add_argument('--subtomogram_path', '-a',
        type=verified_file(),
        help='''path to a subtomogram average file''')
    parser.add_argument('--star_and_subtomogram', '-P',
        type=json.loads,
        help='''combined corresponding --star_path and --subtomogram_path, can
            be used in case there are multiple star and subtomogram average
            files; the argument must be JSON-like and enclosed in single quotes,
            e.g.: '{"file_ABC.star": "file_ABC.bcif", "file_DEF.star":
            "file_DEF.bcif"}', however file names do not have to match exactly
            and the only limitation on keys is that they must be unique; keys
            are paths to *.star files, values are paths to the corresponding
            subtomogram average files; mutually exclusive with the --star_path
            and --subtomogram_path arguments''')
    parser.add_argument('--structure_path', '-S',
        type=verified_file(),
        help='''path to a structure file with atomic coordinates''')
    parser.add_argument('--tomogram_path', '-r',
        type=verified_file(),
        help='''path to a reconstructed tomogram file representing volume in
            which particles are located''')
    parser.add_argument('--tomo_name', '-n',
        type=str,
        help='''a unique identifier used to refer to this tomogram in a *.star
            file; if not provided, the entire *.star file is read''')
    parser.add_argument('--micrograph_name', '-N',
        type=str,
        help='''micrograph name; if not provided, the entire *.star file is
            read''')
    parser.add_argument('--scaling', '-x',
        action='store_true',
        help='''scale particle coordinates by image pixel size - it is either
            from rlnImagePixelSize or rlnDetectorPixelSize and
            rlnMagnification''')
    parser.add_argument('--quality', '-q',
        action='store_true',
        help='''use the default quality settings for the representations;
            without this flag, the lowest quality settings are used to prevent
            WebGL crashes''')
    parser.add_argument('--skip_downsampling', '-d',
        action='store_true',
        help='''skip downsampling, the purpose of which is to reduce the file
            size in order to improve performance in Mol* Viewer; by default,
            downsampling is performed automatically at the beginning of the
            processing with default parameters of the downsampling library''')
    parser.add_argument('--output_path', '-o',
        required=True,
        type=verified_file(False),
        help='''path to an output *.mvsx file to be visualised in Mol* Viewer;
            may not exist yet, but if it does, it will be overwritten without
            a warning''')
    parser.add_argument('--save_matrices', '-m',
        action='store_true',
        help='''save transformation matrices to a *.json file; their format is a
            list of 4x4 matrices flattened in the column-major order''')
    args = parser.parse_args()
    if (not (args.star_path and args.subtomogram_path)
            and not args.star_and_subtomogram):
        parser.error(
            'the following arguments are required: either both --star_path and --subtomogram_path, or --star_and_subtomogram\n')
    if args.star_and_subtomogram:
        if args.star_path or args.subtomogram_path:
            parser.error(
                'the --star_and_subtomogram argument is mutually exclusive with --star_path and --subtomogram_path\n')
        elif not isinstance(args.star_and_subtomogram, dict):
            parser.error(
                'incorrect format of the --star_and_subtomogram argument\n')
        else:
            for star_path, average_path in args.star_and_subtomogram.items():
                ## shell doesn't expand ~ if the path is in quotes:
                if not pathlib.Path(star_path).expanduser().is_file():
                    parser.error(f'no such file: {star_path}\n')
                if not pathlib.Path(average_path).expanduser().is_file():
                    parser.error(f'no such file: {average_path}\n')
            args.star_and_subtomogram = {
                pathlib.Path(star_path).expanduser():
                    pathlib.Path(average_path).expanduser()
                for star_path, average_path
                    in args.star_and_subtomogram.items()}
    if args.tomo_name and args.micrograph_name:
        parser.error(
            'the --tomo_name and --micrograph_name arguments are mutually exclusive\n')
    return args


class StateBuilder(object):
    """
    Builder of the state of the Mol* Viewer visualisation. Handles parsing the
    structure, subtomogram average, and tomogram files, creating
    representations, and applying transformations based on particle data from
    the *.star file. Based on the molviewspec builder.
    :param molviewspec.builder.Root builder: Builder for MolViewSpec state
        descriptions.
    :param argparse.Namespace args: Command line arguments.
    """

    def __init__(self, args):
        """
        Initializes the StateBuilder with a MolViewSpec builder and command
        line arguments.
        :param argparse.Namespace args: Command line arguments.
        """
        self.builder = molviewspec.create_builder()
        self.args = args

    def buildStructure(self):
        """
        Builds the structure representation. Downloads and parses the structure
        file, and applies the surface representation with specified parameters,
        by default in lower quality settings to prevent WebGL crashes.
        """
        structure = (self.builder
            .download(url=os.path.basename(self.args.structure_path))
            .parse(format=getType(self.args.structure_path))
            .model_structure())
        if not self.args.quality:
            ## these parameters are necessary to prevent WebGL crashes:
            (structure
                .component(selector=[molviewspec.nodes.ComponentExpression(
                                        label_atom_id='C')])
                .representation(type='surface',
                                surface_type='gaussian',
                                size_factor=0.3,
                                custom={'molstar_representation_params':
                                            {'instanceGranularity': True},
                                        'quality': 'lowest'})
                .color(color='purple'))
            ##
        else:
            structure.component().representation().color(color='purple')
        self.structure = structure

    def buildSubtomogram(self, path):
        """
        Builds the subtomogram average representation. Downloads and parses the
        subtomogram average file, and applies the isosurface representation with
        specified parameters, by default in lower quality settings to prevent
        WebGL crashes.
        :param pathlib.Path path: Path to the subtomogram average file.
        """
        subtomogram = (self.builder
            .download(url=os.path.basename(path))
            .parse(format=getType(path))
            .volume())
        if not self.args.quality:
            (subtomogram
                .representation(type='isosurface',
                    ## these parameters are necessary to prevent WebGL crashes:
                                custom={'molstar_representation_params':
                                            {'instanceGranularity': True},
                                        'quality': 'lowest'})
                    ##
                .opacity(opacity=0.2))
        else:
            subtomogram.representation()
        self.subtomogram = subtomogram

    def buildTomogram(self):
        """
        Builds the tomogram representation. Downloads and parses the tomogram
        file, and applies a grid slice representation with specified parameters.
        """
        ## assuming there is only one:
        (self.builder
            .download(url=os.path.basename(self.args.tomogram_path))
            .parse(format=getType(self.args.tomogram_path))
            .volume()
            .representation(type='grid_slice',
                            dimension='z',
                            relative_index=0.5))

    def transform(self, cell_dimensions, is_structure, transformation_matrices):
        """
        Applies transformations to the subtomogram average and structure based
        on the provided transformation matrices.
        :param tuple cell_dimensions: Cell dimensions in angstroms. Used to
            calculate the subtomogram rotation centre.
        :param bool is_structure: Whether to apply transformations to the
            structure representation.
        :param numpy.ndarray[numpy.ndarray[numpy.ndarray[numpy.float64]]]
            transformation_matrices: List of 4x4 transformation matrices.
        """
        subtomogram_rotation_centre = [cell_dimensions[0] / 2,
                                       cell_dimensions[1] / 2,
                                       cell_dimensions[2] / 2]
        if is_structure:
            ## getCoords() returns a numpy array:
            structure_rotation_centre = (
                prody.parsePDB(str(self.args.structure_path))
                     .getCoords().mean(axis=0))
        for matrix in transformation_matrices:
            self.subtomogram.instance(matrix=applyRotationCentre(
                matrix, subtomogram_rotation_centre))
            if is_structure:
                self.structure.instance(matrix=applyRotationCentre(
                    matrix, structure_rotation_centre))


def getType(path):
    """
    Determines the file type based on the file extension. The type is used to
    select the appropriate parser for the file, both in this script and in
    MolViewSpec.
    :param pathlib.Path path: Path to the file whose type is to be determined.
    """
    extension = pathlib.Path(path).suffix.lstrip('.')
    return 'map' if extension == 'mrc' else extension

def downsample(path):
    """
    Sets up a downsampler and delegates the downsampling to the external
    library. Downsampling reduces file size, improving performance in Mol*
    Viewer. Downsampling is performed using the volsegtools library, but its
    input parameters are fixed and cannot be changed by the vistom user. It is
    performed automatically - if not not needed or custom parameters are
    required, the --skip_downsampling flag should be used.
    :param pathlib.Path path: Path to the file to be downsampled.
    """
    downsampler = volsegtools.create_builder()
    downsampler.add_volume_converter(volsegtools.MRCConverter())
    downsampler.add_volume_converter(volsegtools.CIFConverter())
    downsampler.add_segmentation_converter(volsegtools.MRCConverter())
    downsampler.set_downsampling_strategy(volsegtools.TricubicInterpolation())
    downsampler.set_serializer(volsegtools.BCIFSerializer())
    local_store_path = pathlib.Path.cwd() / 'workdir'
    downsampler.set_local_store_path(local_store_path)
    ## value set by trial and error:
    downsampler.set_downsampling_size_threshold(1000)  ## [B]
    downsampled_path = downsampler.build().sync_process([path])
    shutil.rmtree(local_store_path)
    return downsampled_path[-1]  ## a list sorted from largest to smallest

def getParticlesData(path, tomo_name, micrograph_name):
    """
    Reads a *.star file and returns all particle block data (for selected
    tomogram name or micrograph name, if provided). Handles two *.star file
    structures:
    - single data block: accessed via empty string key '',
    - multiple data blocks: looks for "particles" or "images" block.
    :param pathlib.Path path: Path to the *.star file.
    :param str tomo_name: Name of the tomogram to extract data for.
    :param str micrograph_name: Name of the micrograph to extract data for.
    :return: All particle block data (for selected tomogram name or micrograph
        name, if provided).
    :rtype: pandas.core.frame.DataFrame
    """
    ## - one data block in *.star file:
    ## -- dictionary key: [''], len=1
    ## -- dictionary value: type [pandas.DataFrame], len=1 - setting
    ##    always_dict=True
    ## - multiple data blocks in *.star file:
    ## -- dictionary keys: data block names, type [str], len>1
    ## -- dictionary values: type [dict|pandas.DataFrame], len>1
    star_data = starfile.read(path, always_dict=True)
    ## type pandas.DataFrame:
    data = (star_data.get('particles',
                star_data.get('images',
                    star_data.get(''))))  ## if only one data block
    if data is None:  ## default of .get()
        sys.exit(
            f'\nERROR: no particles data block in the *.star file {path}\n')
    column = ('rlnTomoName' if tomo_name
              else 'rlnMicrographName' if micrograph_name
              else None)
    value = (tomo_name if tomo_name
             else micrograph_name if micrograph_name
             else None)
    if column and column not in data.columns:
        sys.exit(f'\nERROR: no {column} column in the *.star file {path}\n')
    elif column in data.columns and not value in data[column].values:
        sys.exit(
            f'\nERROR: {column} "{value}" not present in the *.star file {path}\n')
    return data.query(f"{column} == '{value}'") if column else data

def getPixelSize(path):
    """
    Reads a *.star file and returns a pixel size. It is either read directly
    from rlnImagePixelSize or calculated from rlnDetectorPixelSize and
    rlnMagnification. The function handles two *.star file structures: single
    data block (accessed via empty string key '') and multiple data blocks
    (looks for "optics" block). The pixel size is used to scale particle
    coordinates, if the --scaling flag is set. If the pixel size cannot be
    determined, the function exits with an error message.
    :param pathlib.Path path: Path to the *.star file.
    :return: Pixel size from the optics block.
    :rtype: numpy.float64
    """
    star_content = starfile.read(path, always_dict=True)
    data = star_content.get('optics', star_content.get(''))
    try:
        return data.rlnImagePixelSize.values[0]
    except AttributeError:
        try:
            return (data.rlnDetectorPixelSize[0] * 10000
                        / data.rlnMagnification[0])
        except AttributeError:
            sys.exit(
                f'\nERROR: pixel size column(s) missing in the *.star file {path}\n')

def computeTransformationMatrices(particles_data, cell_dimensions,
                                  origin, scaling_factor):
    """
    Generates 4x4 transformation matrices from particle coordinates, particle
    orientations in subtomogram, and subtomogram orientations in reconstructed
    tomogram. 1st step: rotation matrices are computed from Euler angles. 2nd
    step: translation vectors are computed from particle centred coordinates.
    3rd step: 4x4 transformation matrices are constructed from rotation matrices
    and translation vectors. 4th step: optional shift is applied to the
    translation vectors, if the particle coordinates are outside the tomogram
    volume.
    :param pandas.core.frame.DataFrame particles_data: Particle block data from
        *.star file. Can contain redundant data, but only relevant data is
        used: rlnTomoSubtomogramRot/Tilt/Psi, rlnAngleRot/Tilt/Psi,
        rlnCoordinateX/Y/Z, rlnCenteredCoordinateX/Y/ZAngst.
    :param tuple cell_dimensions: Cell dimensions in angstroms, used to
        determine whether the particle coordinates are within the tomogram
        volume.
    :param tuple origin: Origin of the tomogram in angstroms, used to determine
        whether the particle coordinates are within the tomogram volume.
    :param float scaling_factor: Scaling factor for particle coordinates, used
        to adjust the coordinates.
    :return: List of 4x4 transformation matrices.
    :rtype: numpy.ndarray[numpy.ndarray[numpy.ndarray[numpy.float64]]]
    """
    ## rlnCoordinateX/Y/Z = (unbinned) pixels starting from (1, 1, 1) in the
    ##     top corner of the tomogram;
    ## rlnCenteredCoordinateX/Y/ZAngst = absolute and centred coordinates in
    ##     Angstroms from the centre of the tomogram (since Relion 5);
    ## rlnAngleRot/Tilt/Psi = orientations, rotate the reference into
    ##     observations, Euler angles;
    ## rlnOriginX/YAngstrom = translations, shift observations into the
    ##     reference projection;
    ## rlnTomoSubtomogramRot/Tilt/Psi = map the subtomogram frame to the
    ##     tomogram frame
    subtomogram_orientations = ('rlnTomoSubtomogramRot',
        'rlnTomoSubtomogramTilt', 'rlnTomoSubtomogramPsi')
    coordinates = ('rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ')
    coordinates_centred = ('rlnCenteredCoordinateXAngst',
        'rlnCenteredCoordinateYAngst', 'rlnCenteredCoordinateZAngst')
    transformation_columns = (('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi')
        + subtomogram_orientations + coordinates + coordinates_centred)
    missing = [c for c in transformation_columns
               if c not in particles_data.columns]
    if set(missing) == set(transformation_columns):
        sys.exit(f'\nERROR: no required column found in the *.star file\n')
    if missing:
        print(
            f'\nWARNING: columns not found in the *.star file: {", ".join(missing)}\n')
    ## matrices 4x4:
    matrices = numpy.array([numpy.identity(4)
                            for _ in range(len(particles_data))])
    matrices[:, :3, :3] = (  ## rotation matrices
            scipy.spatial.transform.Rotation.from_euler(
                    'ZYZ',  ## RELION - ZYZ convention, degrees
                    numpy.column_stack((
                        ## subtomogram orientations in reconstructed tomogram:
                        particles_data.rlnTomoSubtomogramRot.values,
                        particles_data.rlnTomoSubtomogramTilt.values,
                        particles_data.rlnTomoSubtomogramPsi.values)),
                    True)
                if all(c not in missing for c in subtomogram_orientations)
                else scipy.spatial.transform.Rotation.identity(
                    shape=(len(particles_data)))
            *  ## composing rotations
            scipy.spatial.transform.Rotation.from_euler(
                    'ZYZ',
                    numpy.column_stack((
                        ## particle orientations in subtomogram:
                        particles_data.rlnAngleRot.values,
                        particles_data.rlnAngleTilt.values,
                        particles_data.rlnAnglePsi.values)),
                    True).inv()
        ).as_matrix()
    coordinate_x, coordinate_y, coordinate_z = (
        coordinates if all(c not in missing for c in coordinates)
        else coordinates_centred)
    c = numpy.column_stack((particles_data[coordinate_x].values,
                            particles_data[coordinate_y].values,
                            particles_data[coordinate_z].values))
    ## without the shift by half the cell_dimensions, the subtomogram averages
    ## may land "outside" the tomogram volume:
    shift = (not numpy.all((c >= origin) & (c <= (origin + cell_dimensions)))
             if cell_dimensions is not None else None)
    shift_value = ([
        cell_dimensions[0] / 2, cell_dimensions[1] / 2, cell_dimensions[2] / 2]
        if shift else [0, 0, 0])
    matrices[:, :3, 3] = numpy.column_stack((  ## coordinates = translation
        (particles_data[coordinate_x].values * scaling_factor + shift_value[0]),
        (particles_data[coordinate_y].values * scaling_factor + shift_value[1]),
        (particles_data[coordinate_z].values * scaling_factor + shift_value[2])))
    return matrices

def applyRotationCentre(matrix, rotation_centre):
    """
    Applies a rotation centre to a transformation matrix. This is necessary to
    ensure that particles are correctly positioned in the tomogram volume.
    :param numpy.ndarray[numpy.ndarray[numpy.float64]] matrix: A 4x4
        transformation matrix.
    :param list rotation_centre: Rotation centre coordinates.
    :return: Flattened transformation matrix with rotation centre applied.
    :rtype: [float]
    """
    ## otherwise the original matrix is modified in-place:
    _matrix = matrix.copy()
    _matrix[:3, 3] = (_matrix[:3, 3] - _matrix[:3, :3] @ rotation_centre)
    return _matrix.flatten('F').tolist()  ## MVSX uses json


if __name__ == '__main__': main()
