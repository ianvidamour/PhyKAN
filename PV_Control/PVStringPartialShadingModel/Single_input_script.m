function Single_input_script(state, Vin)
    G1 = state(1);
    G2 = state(2);
    G3 = state(3);
    G4 = state(4);
    T1 = state(5);
    T2 = state(6);
    T3 = state(7);
    T4 = state(8);
    Vin = Vin;
    model = 'PVStringPartialShadingModel_single_input';
    open_system(model);
    sim(model);
    powers = simout;
    out_power = powers(end, 1);
end
