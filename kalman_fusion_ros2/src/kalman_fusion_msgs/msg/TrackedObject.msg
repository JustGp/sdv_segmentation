# Objeto rastreado. Todo expresado en header.frame_id del TrackedObjectArray (base_frame).
uint32 id
string class_name                 # "unknown" si no hay clase de YOLO
float32 class_confidence          # fraccion de votos de la clase ganadora [0..1]

geometry_msgs/Point position      # x, y filtrados; z = ultima z del cluster
geometry_msgs/Vector3 velocity    # vx, vy estimadas (ver README: relativa o de suelo)
float32 speed                     # |v| en m/s
geometry_msgs/Vector3 size        # tamano del bbox del cluster

# Prediccion SIN medicion a predicted_horizon segundos (marco actual del vehiculo)
float32 predicted_horizon
geometry_msgs/Point predicted_position
float32 predicted_sigma_x         # incertidumbre (1 sigma) de la posicion predicha
float32 predicted_sigma_y

float32 position_sigma_x          # incertidumbre actual (1 sigma)
float32 position_sigma_y
uint32 hits                       # detecciones asociadas en total
uint32 missed_frames              # frames consecutivos sin deteccion (>0 = prediciendo a ciegas)
