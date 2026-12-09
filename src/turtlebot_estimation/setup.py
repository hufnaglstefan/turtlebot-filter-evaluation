from setuptools import setup

package_name = 'turtlebot_estimation'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hufnagls',
    maintainer_email='hufnagls@todo.todo',
    description='Probabilistic Robotics Estimation Nodes',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'kalman_filter_node = turtlebot_estimation.kalman_filter_node:main',
            'ekf_node = turtlebot_estimation.ekf_node:main',
            'particle_filter_node = turtlebot_estimation.particle_filter_node:main',
        ],
    },
)