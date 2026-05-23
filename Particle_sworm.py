import numpy as np

dimensions=2
n_particles=30
low=-5.12
high=5.12

particles = np.random.uniform(low,high, size=(n_particles, dimensions))
V=np.zeros((n_particles,dimensions))
Pbest_X=particles.copy()

def calc(particles):

   return np.sum(np.square(particles),axis=1)

Pbest_score=calc(particles)

gbest_index=np.argmin(Pbest_score)
gbest_X = Pbest_X[gbest_index].copy()
gbest_score = Pbest_score[gbest_index]

w = 0.5
c1 = 1.5
c2 = 1.5
max_iter = 50
for i in range(max_iter):
    r1 = np.random.rand(n_particles, 1)
    r2 = np.random.rand(n_particles, 1)

    V = (w * V) + (c1 * r1 * (Pbest_X - particles)) + (c2 * r2 * (gbest_X - particles))
    particles = particles + V
    particles = np.clip(particles, low, high)
    current_scores = calc(particles)
    mask = current_scores < Pbest_score
    Pbest_score[mask] = current_scores[mask]
    Pbest_X[mask] = particles[mask]
    best_particle_idx = np.argmin(Pbest_score)
    
    # Eğer bu adımda sürüden biri küresel en iyiden (gbest_score) daha iyi bir skor bulduysa:
    if Pbest_score[best_particle_idx] < gbest_score:
        gbest_score = Pbest_score[best_particle_idx]
        gbest_X = Pbest_X[best_particle_idx].copy()
        
    # Her 10 adımda bir sürünün durumunu ekrana yazdırıp gelişimi izleyelim
    if (i + 1) % 10 == 0:
        print(f"İterasyon {i + 1}/{max_iter} -> En İyi Skor (gBest): {gbest_score:.10f}")
   
   
   
        
print("-" * 50)
print("Optimizasyon Tamamlandı!")
print(f"Algoritmanın Bulduğu En İyi Nokta (x1, x2): {gbest_X}")
print(f"Bu Noktadaki Fonksiyon Çıktısı (Hedef 0'dı): {gbest_score:.15f}")
