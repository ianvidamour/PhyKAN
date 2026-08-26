savedata_power = zeros([2000, 1000]);
savedata_current = zeros([2000, 1000]);
savedata_state = zeros([2000, 8]);
for i=1:1:2000
    i
    Irradiation = 400+600*rand(4,1);
    Temperature = 20+rand(4,1)*10;
    G1 = Irradiation(1);
    G2 = Irradiation(2);
    G3 = Irradiation(3);
    G4 = Irradiation(4);
    T1 = 25;
    T2 = 25;
    T3 = 25;
    T4 = 25;
    model = 'PVStringPartialShadingModel';
    open_system(model);
    t = sim(model);
    powers = simout(:, 1);
    currents = simout(:,2);
    voltages = simout(:,3);
    powers_vector = powers(:);
    voltages_vector = voltages(:);
    power_out = zeros([1000,1]);
    current_out = zeros([1000, 1]);
    currents_vector = currents(:);
    for v=1:1:1000
        power_out(v) = interp1(voltages_vector, powers_vector, v/5);
        current_out(v) = interp1(voltages_vector, currents_vector, v/5);
    end
    power_out(isnan(power_out))=0;
    savedata_power(i, :) = power_out';
    savedata_current(i, :) = current_out';
    savedata_state(i, :) = [G1, G2, G3, G4, T1, T2, T3, T4];
end